"""Turn a scanned, joined Sanborn fire insurance atlas into 3D building outlines.

Run ``python -m buildings --help`` for the commands. The steps, in order, are:

    plan      split the map into windows that never cut a building
    trace     outline every building part in each window
    measure   check how much of each outline is inked, to spot stains and water
    figures   cut out every cluster of ink that might be a story number
    read      say which number each cluster is, with a small neural network
    assemble  combine the outlines, numbers and hand corrections
    export    write the GeoJSON, the totals and the web page's data
"""
