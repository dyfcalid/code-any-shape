def geometry():
    return gf.fillet(gf.box((1, .5, .25)), .05, edges=gf.sel.perpendicular('Z'))
