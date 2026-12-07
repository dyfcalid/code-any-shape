def geometry():
    return gf.loft([gf.circle(.5),
        gf.place(gf.rect(.5, .5), at=(0, 0, .8))], caps=True, smooth=True)
