PLATE = (1, .6, .12)
BOSS = (.18, .3)

def geometry():
    plate = gf.box(PLATE, at=(0, 0, PLATE[2] / 2))
    boss = gf.cylinder(BOSS[0], BOSS[1], at=(0, 0, BOSS[1] / 2), segments=48)
    body = gf.union([plate, boss])
    body = gf.hole(body, .2, at=(0, 0, BOSS[1]))
    corners = [(x, y, PLATE[2]) for x in (-.38, .38) for y in (-.18, .18)]
    return gf.hole(body, .08, at=corners, cbore=(.14, .03))
