def geometry():
    return gf.solid([gf.rect(.9, .5, radius=.1),
        gf.rect(.3, .2)], .15, at=(0, 0, .05))
