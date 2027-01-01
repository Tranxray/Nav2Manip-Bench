"""Necessary packing bounds, never a constructive placement or collision check."""
import math


def reviewed_capacity_bound(region, count, minimum_origin_distance, pivot_offset_bound=0.):
    """Exclude only layouts impossible even inside an enlarged bounding box.

    Origins lie within pivot_offset_bound of the reviewed pivot region. Disks
    of radius half the minimum origin spacing have disjoint interiors. Their
    union fits inside the origin bounding rectangle dilated by that radius;
    comparing areas provides an optimistic capacity bound, including holes and
    disconnected regions. The exact rectangle-disk area avoids polygon-buffer
    approximation errors. Passing this test does not establish feasibility.
    """
    if region.is_empty:
        return dict(possible=False, reason='empty_reviewed_region', upper_bound=0)
    if count <= 1 or minimum_origin_distance <= 0:
        return dict(possible=True, reason='not_excluded', upper_bound=None)
    x0,y0,x1,y1 = region.bounds
    width = x1-x0+2*max(0., pivot_offset_bound)
    height = y1-y0+2*max(0., pivot_offset_bound)
    distance = float(minimum_origin_distance)
    if math.hypot(width,height)+1e-9 < distance:
        return dict(possible=False, reason='reviewed_diameter_below_pair_spacing', upper_bound=1)
    radius = .5*distance
    disk_area = math.pi*radius**2
    enclosing_area = width*height+2*radius*(width+height)+disk_area
    upper = math.floor((enclosing_area+1e-9)/disk_area)
    return dict(possible=upper>=count, reason='not_excluded' if upper>=count else 'reviewed_packing_area_bound', upper_bound=upper)
