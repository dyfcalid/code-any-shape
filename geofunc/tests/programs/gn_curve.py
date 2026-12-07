def geometry():
    path = gf.gn.geo.curve_bezier_segment(start=(-.45, -.1, -.15), start_handle=(-.1, -.5, .05), end_handle=(.6, .45, -.55), end=(.4, .15, .2), resolution=32)
    return gf.sweep(path,
        gf.circle(.05, segments=16), caps=True)
