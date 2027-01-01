"""Existential navigation and generic grasp-potential screening before placement.

A kept polygon has a fixed-yaw, stowed-robot grid route and a generic joint-limited
TCP workspace plus a clear tool corridor. This is deliberately not an object-
specific grasp or full articulated motion certificate.
"""
from collections import OrderedDict, deque
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy.ndimage import label
from shapely import affinity
from shapely.geometry import Point, box, mapping, shape
from shapely.ops import unary_union

from long_horizon_vla.app.task.momanip.native_support_surfaces import polygons

ROBOT_SUPPORT_POLICY = dict(witness_lookup_tolerance_m=1e-7, navigation_subcells=2, yaw_count=16, stand_spacing_m=.18, max_stands_per_yaw=10,
    center_cell_m=.10, navigation_margin_m=.01, min_route_length_m=.35,
    navigation_z_min_m=.05, navigation_z_max_m=1.65,
    envelope_height_bands_m=[.03,.35,.65,.85,1.10],
    tool_radius_m=.04, side_tool_height_m=.10, top_tool_height_m=.18,
    top_transit_lift_m=.22, workspace_height_tolerance_m=.061,
    workspace_xy_half_cell_m=[.06,.085], route_model='fixed_yaw_holonomic_stowed_full_robot_envelope',
    grasp_model='generic_joint_limited_workspace_and_tool_corridor',
    rejection_is_proof_of_impossibility=False)
# Use the selected asset view, including isolated production/preprocessing runs.
PROFILE_PATH = Path(os.environ.get('MOMANIP_ROBOT_SUPPORT_PROFILE') or
                    str(Path(os.environ.get('LHVLA_STORAGE_ROOT',
                        str(Path(__file__).resolve().parents[3] / 'storage'))) /
                        'momanip_robot_support_profile.json'))

@lru_cache(maxsize=4)
def _profile(path, mtime, size):
    return json.loads(Path(path).read_text())

def load_robot_profile(path=PROFILE_PATH):
    path=Path(path);stat=path.stat()
    return _profile(str(path),stat.st_mtime_ns,stat.st_size)

@lru_cache(maxsize=16)
def _file_hash(path, mtime, size):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def robot_profile_identity():
    p=load_robot_profile()
    for filename, expected in p['source_files'].items():
        stat=Path(filename).stat()
        if _file_hash(filename,stat.st_mtime_ns,stat.st_size)!=expected:
            raise ValueError('Robot support profile is stale; rebuild it before screening')
    return dict(sha256=hashlib.sha256(PROFILE_PATH.read_bytes()).hexdigest(),robot_family=p['robot_family'],
                source_files=p['source_files'])


def raster_instances(meshes, xs, ys, bottom, top):
    """Conservative pixel coverage; preserve overlapping retained instances."""
    result={};dx=xs[1]-xs[0];dy=ys[1]-ys[0]
    grouped={}
    for m in meshes:grouped.setdefault(m.instance_path,[]).append(m)
    for path,parts in grouped.items():
        selected=[]
        for part in parts:
            t=part.triangles
            t=t[(t[:,:,2].max(axis=1)>=bottom)&(t[:,:,2].min(axis=1)<=top)]
            if len(t):selected.append(t[:,:,:2])
        if not selected:continue
        t=np.concatenate(selected)
        pixels=np.rint((t-[xs[0],ys[0]])/[dx,dy]).astype(np.int32)
        lo=np.maximum(pixels.min(axis=(0,1))-1,[0,0]);hi=np.minimum(pixels.max(axis=(0,1))+1,[len(xs)-1,len(ys)-1])
        if np.any(hi<lo):continue
        mask=np.zeros(tuple((hi-lo+1)[::-1]),np.uint8)
        # Each polygon must be filled independently; a single fillPoly call
        # applies an even-odd rule across overlapping triangles.
        for tri in pixels:cv2.fillConvexPoly(mask,tri-lo,1)
        mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
        result[path]=(slice(int(lo[1]),int(hi[1]+1)),slice(int(lo[0]),int(hi[0]+1)),mask.astype(bool))
    return result


class RobotNavigation:
    def __init__(self, freemap, meshes, profile):
        cv2.setNumThreads(1)
        self.source_map=np.asarray(freemap)
        xs,ys=self.source_map[0,1:],self.source_map[1:,0]
        factor=ROBOT_SUPPORT_POLICY['navigation_subcells']
        offsets=(np.arange(factor)+.5)/factor-.5
        self.xs=(xs[:,None]+offsets*(xs[1]-xs[0])).ravel()
        self.ys=(ys[:,None]+offsets*(ys[1]-ys[0])).ravel()
        self.map=np.zeros((len(self.ys)+1,len(self.xs)+1))
        self.map[0,1:]=self.xs;self.map[1:,0]=self.ys
        self.map[1:,1:]=np.repeat(np.repeat(self.source_map[1:,1:],factor,axis=0),factor,axis=1)
        self.dx=float(self.xs[1]-self.xs[0]);self.dy=float(self.ys[1]-self.ys[0])
        if not np.allclose(np.diff(self.xs),self.dx) or not np.allclose(np.diff(self.ys),self.dy):
            raise ValueError('Robot screening requires a uniform freemap')
        self.meshes=meshes;self.profile=profile
        self.original=self.map[1:,1:]==1
        self.parts=raster_instances(meshes,self.xs,self.ys,.05,max(1.65,max(s['center'][2]+s['radius'] for s in profile['navigation_spheres'])))
        self.count=np.zeros(self.original.shape,np.int32)
        for rs,cs,mask in self.parts.values():self.count[rs,cs]+=mask
        self.kernels={};self.maps=OrderedDict();self.states=OrderedDict();self.layer_maps=OrderedDict()
        self.layers=[]
        bands=ROBOT_SUPPORT_POLICY['envelope_height_bands_m']
        bands=[*bands[:-1],max(bands[-1],max(s['center'][2]+s['radius'] for s in profile['navigation_spheres']))]
        for bottom,top in zip(bands[:-1],bands[1:]):
            spheres=[s for s in profile['navigation_spheres'] if s['center'][2]+s['radius']>=bottom and s['center'][2]-s['radius']<=top]
            hull=unary_union([Point(s['center'][:2]).buffer(s['radius'],quad_segs=12) for s in spheres]).convex_hull
            parts=raster_instances(meshes,self.xs,self.ys,bottom,top);counts=np.zeros(self.original.shape,np.int32)
            for rs,cs,mask in parts.values():counts[rs,cs]+=mask
            self.layers.append((hull,parts,counts))
        self.footprint=unary_union([Point(s['center'][:2]).buffer(s['radius'],quad_segs=12) for s in profile['navigation_spheres']]).convex_hull
        self.height=max(s['center'][2]+s['radius'] for s in profile['navigation_spheres'])

    def free(self, removed):
        key=tuple(sorted(removed))
        if key not in self.maps:
            from long_horizon_vla.task.native_scene_variant import cleared_freemap
            # Use the identical floor/attribution rule used by runtime variants.
            count=self.count.copy()
            touched=np.zeros(self.original.shape,bool)
            for path in key:
                if path in self.parts:
                    rs,cs,mask=self.parts[path];count[rs,cs]-=mask;touched[rs,cs]|=mask
            possible=np.any(touched & ~self.original & (count==0))
            grid,_=cleared_freemap(self.source_map,self.meshes,key) if possible else (self.source_map,None)
            factor=ROBOT_SUPPORT_POLICY['navigation_subcells']
            self.maps[key]=np.repeat(np.repeat(grid[1:,1:]==1,factor,axis=0),factor,axis=1)
            while len(self.maps)>16:self.maps.popitem(last=False)
        return self.maps[key]

    def _layer_free(self, removed):
        key=tuple(sorted(removed))
        if key not in self.layer_maps:
            values=[]
            for _,parts,counts in self.layers:
                count=counts.copy()
                for path in key:
                    if path in parts:
                        rs,cs,mask=parts[path];count[rs,cs]-=mask
                values.append(count==0)
            self.layer_maps[key]=values
            while len(self.layer_maps)>16:self.layer_maps.popitem(last=False)
        return self.layer_maps[key]

    def _valid(self, removed, yaw_index):
        # Authoritative navigation occupancy applies to the base. Upper-body
        # geometry is checked separately by height, allowing safe overhangs.
        free=self.free(removed)
        layers=self._layer_free(removed)
        yaw=yaw_index*2*np.pi/ROBOT_SUPPORT_POLICY['yaw_count']
        valid=np.ones_like(free)
        for band,(hull,_,_) in enumerate(self.layers):
            key=(yaw_index,band)
            if key not in self.kernels:
                footprint=affinity.rotate(hull,yaw,origin=(0,0),use_radians=True).buffer(
                    ROBOT_SUPPORT_POLICY['navigation_margin_m']+np.hypot(self.dx,self.dy)/2)
                extent=max(abs(v) for v in footprint.bounds)
                nc=int(np.ceil(extent/abs(self.dx)))+1;nr=int(np.ceil(extent/abs(self.dy)))+1
                x,y=np.meshgrid(np.arange(-nc,nc+1)*self.dx,np.arange(-nr,nr+1)*self.dy)
                self.kernels[key]=shapely.intersects_xy(footprint,x,y).astype(np.uint8)
            occupied_free=(layers[band]&free) if band==0 else layers[band]
            valid &= cv2.erode(occupied_free.astype(np.uint8),self.kernels[key],borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        return valid

    def state(self, removed, yaw_index):
        key=(hashlib.sha256(b''.join(g.tobytes() for g in [self.free(removed),*self._layer_free(removed)])).digest(),yaw_index)
        if key in self.states:
            self.states.move_to_end(key);return self.states[key]
        valid=self._valid(removed,yaw_index)
        original=self._valid((),yaw_index) if removed else valid
        labels,n=label(valid)
        roots=set(np.unique(labels[original&valid]))-{0}
        valid&=np.isin(labels,list(roots))
        self.states[key]=(valid,original)
        while len(self.states)>128:self.states.popitem(last=False)
        return valid,original

    def route(self, removed, yaw_index, row, col):
        valid,original=self.state(removed,yaw_index)
        if not valid[row,col]:return None
        goal=(int(row),int(col));queue=deque([goal]);parent={goal:None};dist={goal:0.}
        while queue and len(parent)<6000:
            cell=queue.popleft();r,c=cell
            if original[r,c] and dist[cell]>=ROBOT_SUPPORT_POLICY['min_route_length_m'] and np.hypot((r-row)*self.dy,(c-col)*self.dx)>=.30:
                cells=[];cur=cell
                while cur is not None:cells.append(cur);cur=parent[cur]
                # Only remove collinear nodes: generic simplification could cut corners.
                reduced=[cells[0]]
                for k in range(1,len(cells)-1):
                    if (cells[k][0]-cells[k-1][0],cells[k][1]-cells[k-1][1]) != (cells[k+1][0]-cells[k][0],cells[k+1][1]-cells[k][1]):reduced.append(cells[k])
                reduced.append(cells[-1])
                return dict(start_xy=[float(self.xs[cells[0][1]]),float(self.ys[cells[0][0]])],
                    stand_xy=[float(self.xs[col]),float(self.ys[row])],yaw_rad=float(yaw_index*2*np.pi/ROBOT_SUPPORT_POLICY['yaw_count']),
                    path_xy=[[float(self.xs[c]),float(self.ys[r])] for r,c in reduced],path_length_m=float(dist[cell]))
            for dr,dc,step in [(1,0,abs(self.dy)),(-1,0,abs(self.dy)),(0,1,abs(self.dx)),(0,-1,abs(self.dx))]:
                nxt=(r+dr,c+dc)
                if 0<=nxt[0]<valid.shape[0] and 0<=nxt[1]<valid.shape[1] and valid[nxt] and nxt not in parent:
                    parent[nxt]=cell;dist[nxt]=dist[cell]+step;queue.append(nxt)
        return None


class RobotSupportReviewer:
    def __init__(self, freemap, meshes, profile=None):
        self.profile=profile or load_robot_profile()
        self.navigation=RobotNavigation(freemap,meshes,self.profile)
        self.workspaces={}

    def workspace(self,z,family):
        key=(float(z),family)
        if key not in self.workspaces:
            half=ROBOT_SUPPORT_POLICY['workspace_xy_half_cell_m']
            chosen=[(i,s) for i,s in enumerate(self.profile['workspace_samples']) if s['family']==family and abs(s['tcp_xyz'][2]-z)<=ROBOT_SUPPORT_POLICY['workspace_height_tolerance_m']]
            self.workspaces[key]=(unary_union([box(s['tcp_xyz'][0]-half[0],s['tcp_xyz'][1]-half[1],s['tcp_xyz'][0]+half[0],s['tcp_xyz'][1]+half[1]) for i,s in chosen]),[i for i,s in chosen])
        return self.workspaces[key]

    def screen(self,patch,regions,index,removed):
        policy=ROBOT_SUPPORT_POLICY;whole=unary_union(regions)
        if whole.is_empty:return [],dict(status='not_screened',reason='no_geometric_region',witnesses=[],coverage=[])
        lo,bo,hi,to=whole.bounds
        cells=[];step=policy['center_cell_m']
        for x in np.arange(np.floor(lo/step)*step,hi,step):
            for y in np.arange(np.floor(bo/step)*step,to,step):
                part=whole.intersection(box(x,y,x+step,y+step))
                if part.area>1e-8:cells.append(part)
        remaining=whole;accepted=[];witnesses=[];coverage=[];tried=0;nav=self.navigation
        bounds=(lo-1.5,bo-1.5,hi+1.5,to+1.5)
        modes=[]
        for family,offset in [('side',policy['side_tool_height_m']),('top',policy['top_tool_height_m'])]:
            workspace,ids=self.workspace(patch['z']+offset,family)
            if workspace.is_empty:continue
            lift=policy['top_transit_lift_m'] if family=='top' else 0.
            obstacle,_=index.projected(bounds,patch['z']+offset+lift-policy['tool_radius_m'],patch['z']+offset+lift+policy['tool_radius_m'])
            obstacle=obstacle.buffer(policy['tool_radius_m']);shapely.prepare(obstacle)
            descent=None
            if lift:
                descent,_=index.projected(bounds,patch['z']+offset-policy['tool_radius_m'],patch['z']+offset+lift+policy['tool_radius_m'])
                descent=descent.buffer(policy['tool_radius_m'])
            modes.append((family,workspace,ids,obstacle,descent))
        if not modes:return [],dict(status='no_witness',reason='outside_sampled_robot_workspace',witnesses=[],coverage=[])
        for yaw_index in range(policy['yaw_count']):
            valid,_=nav.state(removed,yaw_index)
            r,c=np.nonzero(valid)
            take=(nav.xs[c]>=lo-1.2)&(nav.xs[c]<=hi+1.2)&(nav.ys[r]>=bo-1.2)&(nav.ys[r]<=to+1.2)
            r,c=r[take],c[take]
            yaw=yaw_index*2*np.pi/policy['yaw_count'];cs,sn=np.cos(yaw),np.sin(yaw)
            target=np.array([whole.centroid.x,whole.centroid.y]);stand=np.column_stack((nav.xs[c],nav.ys[r]));delta=target-stand
            forward=delta[:,0]*cs+delta[:,1]*sn;lateral=-delta[:,0]*sn+delta[:,1]*cs
            order=np.argsort(abs(forward-.70)+abs(lateral)*.4)
            selected=[]
            for j in order:
                xy=stand[j]
                if any(np.linalg.norm(xy-old)<policy['stand_spacing_m'] for old in selected):continue
                selected.append(xy)
                if len(selected)>policy['max_stands_per_yaw']:break
                route=None;tried+=1
                for family,workspace,ids,obstacle,descent in modes:
                    reach=affinity.translate(affinity.rotate(workspace,yaw,origin=(0,0),use_radians=True),*xy).intersection(remaining)
                    if descent is not None:reach=reach.difference(descent)
                    if reach.is_empty:continue
                    origin=Point(xy)
                    if obstacle.intersects(origin):continue
                    parts=[]
                    for cell in cells:
                        part=cell.intersection(reach)
                        if part.area<1e-8:continue
                        # A whole convex swept tool corridor, not only a center ray.
                        corridor=unary_union([origin,part]).convex_hull
                        if not obstacle.intersects(corridor):parts.append(part)
                    if not parts:continue
                    if route is None:route=nav.route(removed,yaw_index,r[j],c[j])
                    if route is None:break
                    kept=unary_union(parts)
                    witness={**route,'family':family,'workspace_sample_ids':ids}
                    wi=len(witnesses);witnesses.append(witness)
                    coverage.append(dict(witness_index=wi,polygon=mapping(kept)))
                    accepted.append(kept);remaining=remaining.difference(kept)
                    if remaining.area<1e-7:break
                if remaining.area<1e-7:break
            if remaining.area<1e-7:break
        kept=unary_union(accepted)
        result=[p for p in polygons(kept) if p.area>=.0001]
        return result,dict(status='passed' if result else 'no_witness',reason=None if result else 'no_sampled_safe_route_and_grasp_potential',
            before_area_m2=whole.area,after_area_m2=sum(p.area for p in result),checked_stands=tried,
            witnesses=witnesses,coverage=coverage,navigation_scope=policy['route_model'],
            grasp_scope=policy['grasp_model'],object_specific_grasp_validated=False,
            whole_arm_motion_validated=False)


def placement_regions(patch,index,config):
    """Same placement/foreign-contact check used by the geometry audit."""
    from long_horizon_vla.app.task.momanip.native_support_surfaces import filter_patch
    surface=shape(patch['support_polygon'])
    regions,reason,_=filter_patch({**patch,'support':surface},index,config)
    foreign,_=index.excluding_instances({patch['instance_path']}).projected(surface.bounds,patch['z'],patch['z']+config.surface_epsilon_m)
    if not foreign.is_empty:
        blocked=foreign.buffer((config.object_radius_m+config.obstacle_margin_m)/np.cos(np.pi/64),quad_segs=16)
        regions=[part for region in regions for part in polygons(region.difference(blocked)) if part.area>=config.min_center_region_area_m2]
    return regions,reason


def merge_baseline(evidence,regions,baseline):
    """Removing more obstacles preserves existing route/corridor witnesses."""
    before,before_evidence=baseline
    if not before:return regions,evidence
    offset=len(evidence['witnesses'])
    evidence={**evidence,'witnesses':evidence['witnesses']+before_evidence['witnesses'],
        'coverage':evidence['coverage']+[{**c,'witness_index':c['witness_index']+offset} for c in before_evidence['coverage']]}
    regions=list(polygons(unary_union([*regions,*before])))
    evidence.update(status='passed',reason=None,after_area_m2=sum(r.area for r in regions))
    return regions,evidence


def apply_robot_review(report,inventory,meshes,freemap):
    from copy import deepcopy
    from collections import Counter
    from long_horizon_vla.app.task.momanip.native_support_surfaces import ObstacleIndex,DiscoveryConfig
    from long_horizon_vla.task.native_scene_cleanup import NativeCleanupPlanner
    from long_horizon_vla.task.native_support_audit import cleanup_policy,policy,digest,ACCEPTED
    report=deepcopy(report)
    reviewer=RobotSupportReviewer(freemap,meshes)
    planner=NativeCleanupPlanner(meshes,cleanup_policy());index=ObstacleIndex(meshes)
    config=DiscoveryConfig(**{**inventory['config'],'object_radius_m':.05,'object_height_m':.20})
    patches={p['patch_id']:p for p in inventory['patches']}
    for row in report['patches']:
        row['removed_approach']=[];row['approach_cleanup_groups']=[]
        if row['status']=='exclude':continue
        patch=patches[row['patch_id']]
        proposal=planner.propose(inventory,patch)
        surface=sorted(i.path for i in proposal.surface_items)
        if surface!=row['removed_surface']:
            raise ValueError('Geometry audit cleanup changed; recompute geometry before robot review')
        baseline_regions=[shape(p) for p in row.get('pre_access_center_regions',[])]
        # Tiny patches with no eroded placement center cannot be rescued by chairs.
        if not baseline_regions and shape(patch['support_polygon']).buffer(-config.object_radius_m-config.edge_margin_m).is_empty:
            row['robot_screen']=dict(status='not_screened',reason='no_geometric_region',witnesses=[],coverage=[])
            row['reference_center_regions']=[];row['reference_center_area_m2']=0.;row['status']='review'
            continue
        groups={g['root']:g for g in proposal.approach_groups}
        roots=[i.path for i in proposal.approach_candidates if i.path in groups]
        trials=[];cache={};baseline=None
        def evaluate(chosen):
            nonlocal baseline
            key=tuple(sorted(chosen))
            if key in cache:return cache[key]
            approach=sorted(set().union(*(set(groups[r]['paths']) for r in key))-set(surface)) if key else []
            removed=surface+approach;clean=index.excluding_instances(removed)
            geometric,_=placement_regions(patch,clean,config) if key else (baseline_regions,None)
            kept,evidence=reviewer.screen(patch,geometric,clean,removed)
            if key and baseline is not None:kept,evidence=merge_baseline(evidence,kept,baseline)
            trials.append(dict(roots=list(key),area_m2=sum(p.area for p in kept),status=evidence['status']))
            cache[key]=(kept,evidence,approach,geometric)
            return cache[key]
        best_key=();best=evaluate(())
        baseline=(best[0],best[1]);base_area=sum(p.area for p in best[0]);geometry_area=sum(p.area for p in baseline_regions)
        if roots and (geometry_area==0 or base_area<geometry_area*.99):
            budget=proposal.config.max_approach_removals
            plans=[roots[:budget]]
            if len(roots)>budget:plans.append(roots[-budget:])
            for plan in plans:
                candidate=evaluate(plan)
                if sum(p.area for p in candidate[0])>sum(p.area for p in best[0])+1e-5:
                    best_key=tuple(sorted(plan));best=candidate
            if best_key:
                # Keep a smaller plan when it retains essentially the same area.
                desired=sum(p.area for p in best[0])*.99
                for root in list(best_key):
                    smaller=tuple(r for r in best_key if r!=root)
                    candidate=evaluate(smaller)
                    if sum(p.area for p in candidate[0])>=max(base_area,desired):
                        best_key=smaller;best=candidate
        kept,evidence,approach,geometric=best
        kept=[p for p in kept if p.area>=.0004]
        evidence.update(after_area_m2=sum(p.area for p in kept),baseline_area_m2=base_area,cleanup_trials=trials,
            status='passed' if kept else 'no_witness')
        row['pre_robot_center_regions']=[mapping(p) for p in geometric]
        row['robot_screen']=evidence
        row['removed_approach']=approach
        row['approach_cleanup_groups']=[groups[r] for r in best_key]
        row['reference_center_regions']=[mapping(p) for p in kept]
        row['reference_center_area_m2']=sum(p.area for p in kept)
        row['reasons']=[] if kept else [evidence.get('reason') or 'no_sampled_safe_route_and_grasp_potential']
        row['status']=('clean_then_keep' if surface or approach else 'keep') if kept else 'review'
    report.update(policy=policy(),robot_screen_complete=True,robot_profile=robot_profile_identity(),
                  robot_navigation_freemap_sha256=report['access_input']['freemap_sha256'],
                  robot_freemap_values_sha256=hashlib.sha256(np.asarray(freemap,dtype='<f8').tobytes()).hexdigest(),
                  scope='placement_and_stowed_robot_navigation_and_generic_grasp_potential; not_object_specific_execution')
    report['status_counts']=dict(Counter(p['status'] for p in report['patches']))
    report['reason_counts']=dict(Counter(r for p in report['patches'] for r in p['reasons']))
    report['allowed_support_ids']=sorted(p['patch_id'] for p in report['patches'] if p['status'] in ACCEPTED)
    accepted=Counter(p['instance_path'] for p in report['patches'] if p['status'] in ACCEPTED)
    for item in report['instances']:item['accepted_support_count']=accepted[item['path']]
    report['audit_id']=digest({k:v for k,v in report.items() if k!='audit_id'})
    return report


def covering_witness(row, xy):
    """Find a witness, allowing only numerical roundoff at shared boundaries."""
    point=Point(xy)
    screen=row['robot_screen']
    nearest=None
    nearest_distance=ROBOT_SUPPORT_POLICY['witness_lookup_tolerance_m']
    for item in screen['coverage']:
        polygon=shape(item['polygon'])
        witness=screen['witnesses'][item['witness_index']]
        if polygon.covers(point):
            return witness
        distance=polygon.distance(point)
        if distance<=nearest_distance:
            nearest=witness;nearest_distance=distance
    if nearest is not None:
        return nearest
    raise ValueError('Target center has no audited robot witness')
