def geometry():
    body = gf.solid([gf.rect(.9, .6)], .3)
    return gf.shell(body, .03, open=gf.sel.extreme('+Z'))
