def geometry():
    bowl = gf.lathe(gf.bezier([(0, 0), (.3, 0), (.42, .12), (.5, .3)], handles='AVVAAAAA'))
    return gf.thicken(bowl, .02)
