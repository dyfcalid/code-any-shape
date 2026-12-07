def geometry():
    half = gf.delete(gf.box((.3, .8, .5), at=(-.15, 0, .25)), gf.sel.normal('+X'))
    return gf.subsurf(gf.mirror(half), 1)
