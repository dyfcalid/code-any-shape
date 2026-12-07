def geometry():
    block = gf.box((1, .6, .25), at=(0, 0, .125))
    block = gf.hole(block, .12, at=[(-.32, 0, .25), (.32, 0, .25)])
    return gf.hole(block, .14, .15, at=(0, 0, .25), cbore=(.26, .05))
