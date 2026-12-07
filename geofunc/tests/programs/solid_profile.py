def geometry():
    outline = gf.polygon([(-.5, -.3), (.5, -.3), (.5, .1), (.1, .3), (-.5, .3)])
    return gf.solid([outline,
        gf.circle(.1, at=(-.2, 0))], .2)
