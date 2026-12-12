from environment.map_generator import generate_map
from environment.state import GameState
from visualization.boards import draw_board

routes, obstacles = generate_map(seed=44)

state = GameState(
    routes=routes,
    obstacles=obstacles
)

print("GambitRL Initialized")
print("--------------------")
print("Dimensions:", state.dimensions)
print("Routes:", len(state.routes))
print("Obstacles:", len(state.obstacles))
print("Shield Budget:", state.shield_budget)
print("Intruder Budget:", state.intruder_budget)

draw_board(
    routes=state.routes,
    obstacles=state.obstacles,
    dimensions=state.dimensions,
    spawn=state.spawn,
    base=state.base_position
)
