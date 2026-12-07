def geometry():
    base = gf.box((1, .75, .375), at=(0, 0, .1875))
    return gf.chamfer(base, .04, edges=gf.sel.edges_of(gf.sel.extreme('+Z')))
