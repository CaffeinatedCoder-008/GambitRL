import random

def generate_map(seed):
    rng = random.Random(seed)
    route_1 = [(0,0), (0,1), (0,2), (0,3), (0,4), (0,5), (0,6), (1,6), (2,6), (3,6), (4,6), (5,6), (6,6)]
    route_2 = [(0,0), (1,0), (2,0), (3,0), (4,0), (5,0), (6,0), (6,1), (6,2), (6,3), (6,4), (6,5), (6,6)]
    route_3 = [(0,0), (0,1), (1,1), (2,1), (2,2), (2,3), (3,3), (4,3), (4,4), (4,5), (5,5), (6,5), (6,6)]

    grid_coords = set()
    route_coords = set()

    for r_i in [route_1,route_2,route_3]:
        for coord in r_i:
            route_coords.add(coord)

    for i in range(0,7):
        for j in range(0,7):
            grid_coords.add((i,j))

    valid = sorted(grid_coords.difference(route_coords))
    sampled_coords = rng.sample(valid, 6)

    return [route_1,route_2,route_3], set(sampled_coords)
