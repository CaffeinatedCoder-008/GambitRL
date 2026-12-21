import random
import argparse
import pygame

from environment.entities import Intruder, Tower
from config import load_map, MODELS_DIR
from environment.mechanics import (
    check_episode_status,
    combat_tick,
    deploy_intruder,
    deploy_tower,
    is_valid_placement,
    start_next_wave,
)
from environment.state import GameState, Phase
from agents.learned import load_learned_shield,describe_action
from agents.shield import ShieldAgent

COMBAT_SEED = 44   
ai_shield = None
WIDTH, HEIGHT = 1200, 800
ROWS = COLS = 7
CELL_SIZE = 72
BOARD_WIDTH = COLS * CELL_SIZE
BOARD_HEIGHT = ROWS * CELL_SIZE
BOARD_X, BOARD_Y = 55, 135
HUD_X, HUD_Y = 610, 105
HUD_WIDTH, HUD_HEIGHT = 545, 625

AI_INTERVAL_MS = 700
AI_ELAPSED_MS = 0
last_action = None
COMBAT_INTERVAL_MS = 550
FAST_COMBAT_INTERVAL_MS = 100

FLASH_COST = Tower.TOWER_CONFIGS["Flash"]["cost"]
TANK_COST = Tower.TOWER_CONFIGS["Tank"]["cost"]
MELEE_COST = Intruder.INTRUDER_CONFIGS["Melee"]["cost"]

# ── SYNTHWAVE THEME ──────────────────────────

# Core interface
BACKGROUND = (23, 22, 37)
PANEL = (36, 34, 56)
PANEL_BORDER = (72, 64, 95)

CELL_COLOUR = (48, 44, 73)
GRID_COLOUR = (81, 75, 112)

WHITE = (245, 239, 250)
MUTED = (166, 160, 197)

# Status indicators
GREEN = (124, 232, 194)
RED = (255, 100, 140)
YELLOW = (255, 198, 109)

# Tower colours
FLASH_COLOUR = (101, 221, 232)
TANK_COLOUR = (182, 165, 232)
DEAD_TOWER_COLOUR = (105, 100, 124)

# Game entities
INTRUDER_COLOUR = (255, 100, 140)
OBSTACLE_COLOUR = (91, 85, 116)

# Routes
ROUTE_COLOURS = [
    (101, 221, 232),   # Cyan
    (255, 141, 181),   # Neon Pink
    (182, 138, 255),   # Violet
]

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("GambitRL | Multi-Agent Tower Defense")
clock = pygame.time.Clock()

font_title = pygame.font.SysFont("arial", 30, bold=True)
font_heading = pygame.font.SysFont("arial", 21, bold=True)
font_body = pygame.font.SysFont("arial", 17)
font_small = pygame.font.SysFont("arial", 14)
font_cell = pygame.font.SysFont("arial", 13, bold=True)

routes, obstacles = load_map()   # same map the agents train on (see config.py)

state = GameState(routes, obstacles)
combat_rng = random.Random(COMBAT_SEED)
selected_cell = None
selected_route = 0
last_message = "Select a valid cell and deploy your towers."
combat_elapsed_ms = 0
terminal_result = None
fast_combat = False

def ai_action(game):
    global last_action, last_message
    if ai_shield is None:
        return
    result = ai_shield.act_once(game) 
    if result is not None:
        action, known = result
        
        if action == ('END_DEPLOYMENT',):
            last_action = "Shield deployment finished"
        else:
            last_action = describe_action(action)


def draw_text(surface, text, font, colour, position):
    image = font.render(str(text), True, colour)
    surface.blit(image, position)
    return image.get_rect(topleft=position)

def draw_health_bar(x, y, width, height, current, maximum):
    ratio = 0 if maximum <= 0 else max(0, min(1, current / maximum))
    pygame.draw.rect(screen, (65, 35, 40), (x, y, width, height), border_radius=3)

    if ratio > 0:
        bar_colour = GREEN if ratio > 0.55 else YELLOW if ratio > 0.25 else RED
        pygame.draw.rect(screen, bar_colour,
                         (x, y, max(1, int(width * ratio)), height), border_radius=3)

def cell_rect(position):
    row, col = position
    return pygame.Rect(BOARD_X + col * CELL_SIZE, BOARD_Y + row * CELL_SIZE,
                       CELL_SIZE, CELL_SIZE)

def draw_board():

    for row in range(ROWS):
        for col in range(COLS):
            position = (row, col)
            colour = OBSTACLE_COLOUR if position in obstacles else CELL_COLOUR

            for route_index, route in enumerate(routes):
                if position in route:
                    colour = ROUTE_COLOURS[route_index]
                    break

            if position == state.spawn:
                colour = GREEN
            elif position == state.base_position:
                colour = RED

            rect = cell_rect(position)
            pygame.draw.rect(screen, colour, rect)
            pygame.draw.rect(screen, GRID_COLOUR, rect, 1)

    for tower in state.towers:
        rect = cell_rect(tower.position)
        if not tower.is_alive:
            colour = DEAD_TOWER_COLOUR
        else:
            colour = FLASH_COLOUR if tower.name == "Flash" else TANK_COLOUR

        marker = rect.inflate(-22, -22)
        pygame.draw.rect(screen, colour, marker, border_radius=8)

        label = "F" if tower.name == "Flash" else "T"
        label_image = font_heading.render(label, True, (22, 25, 30))
        screen.blit(label_image, label_image.get_rect(center=marker.center))

        draw_health_bar(rect.x + 12, rect.y + 7, CELL_SIZE - 24, 5,
                        tower.health, tower.max_health)

    intruders_by_position = {}
    for intruder in state.intruders:
        if intruder.is_alive and not intruder.reached_base:
            position = state.routes[intruder.route_id][intruder.path_index]
            intruders_by_position.setdefault(position, []).append(intruder)

    offsets = [(-10, -8), (10, -8), (-10, 10), (10, 10), (0, 0)]
    for position, intruders in intruders_by_position.items():
        rect = cell_rect(position)
        for index, intruder in enumerate(intruders):
            dx, dy = offsets[index % len(offsets)]
            center = (rect.centerx + dx, rect.centery + dy)
            pygame.draw.circle(screen, INTRUDER_COLOUR, center, 13)
            pygame.draw.circle(screen, (65, 25, 30), center, 13, 2)
            draw_health_bar(center[0] - 13, center[1] + 16, 26, 4,
                            intruder.health, intruder.max_health)

    start_rect = cell_rect(state.spawn)
    base_rect = cell_rect(state.base_position)
    draw_text(screen, "START", font_cell, WHITE, (start_rect.x + 8, start_rect.y + 5))
    draw_text(screen, "BASE", font_cell, WHITE, (base_rect.x + 13, base_rect.y + 5))

    if selected_cell is not None:
        if state.phase == Phase.SHIELD_DEPLOYMENT:
            outline = GREEN if is_valid_placement(state, selected_cell) else RED
        else:
            outline = YELLOW
        pygame.draw.rect(screen, outline, cell_rect(selected_cell), 4, border_radius=2)

def draw_legend():
    items = [
        ("Route 1", ROUTE_COLOURS[0]),
        ("Route 2", ROUTE_COLOURS[1]),
        ("Route 3", ROUTE_COLOURS[2]),
        ("Obstacle", OBSTACLE_COLOUR),
        ("Flash", FLASH_COLOUR),
        ("Tank", TANK_COLOUR),
        ("Intruder", INTRUDER_COLOUR),
    ]
    x = BOARD_X
    y = BOARD_Y + BOARD_HEIGHT + 24
    for label, colour in items:
        pygame.draw.rect(screen, colour, (x, y, 15, 15), border_radius=2)
        draw_text(screen, label, font_small, WHITE, (x + 21, y - 1))
        x += 72

def draw_wrapped(text, x, y, max_width):
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if font_small.size(candidate)[0] > max_width:
            draw_text(screen, line, font_small, MUTED, (x, y))
            y += 20
            line = word
        else:
            line = candidate
    if line:
        draw_text(screen, line, font_small, MUTED, (x, y))

PHASE_NAMES = {
    Phase.SHIELD_DEPLOYMENT: "SHIELD DEPLOYMENT",
    Phase.INTRUDER_DEPLOYMENT: "INTRUDER DEPLOYMENT",
    Phase.WAVE_RESOLUTION: "WAVE IN PROGRESS",
    Phase.EPISODE_STATUS: "WAVE COMPLETE",
    Phase.TERMINAL: "EPISODE FINISHED",
}

def draw_phase_controls(x, y):
    if state.phase == Phase.SHIELD_DEPLOYMENT and ai_shield is None:
        lines = [
            (f"1  Flash tower       {FLASH_COST} coins", font_body, FLASH_COLOUR),
            (f"2  Tank tower        {TANK_COST} coins", font_body, TANK_COLOUR),
            (f"Towers deployed: {len(state.towers)}", font_small, WHITE),
            ("Click a valid cell, then press 1 or 2.", font_small, MUTED),
            ("ENTER: finish deployment", font_small, YELLOW),
        ]
    elif state.phase == Phase.SHIELD_DEPLOYMENT and ai_shield is not None:
        lines = [
                    ("Shield AI is placing units, please stand by !", font_body, WHITE),
                    (f"Last AI Action        {last_action}", font_body, MUTED),
                ]
    elif state.phase == Phase.INTRUDER_DEPLOYMENT:
        lines = [
            ("1 / 2 / 3  Select route", font_body, YELLOW),
            (f"Selected route: {selected_route + 1}", font_body, ROUTE_COLOURS[selected_route]),
            (f"M  Deploy Melee unit ({MELEE_COST} coins)", font_body, INTRUDER_COLOUR),
            (f"Units deployed: {len(state.intruders)}", font_small, WHITE),
            ("ENTER: launch wave (at least 1 unit)", font_small, YELLOW),
        ]
    elif state.phase == Phase.WAVE_RESOLUTION:
        lines = [
            (f"Intruders remaining: {len(state.intruders)}", font_body, INTRUDER_COLOUR),
            ("Combat is resolving automatically...", font_small, MUTED),
            ("SPACE: toggle fast combat", font_small, YELLOW),
        ]
    elif state.phase == Phase.EPISODE_STATUS:
        lines = [
            ("The wave has ended.", font_body, WHITE),
            ("ENTER: continue", font_small, YELLOW),
        ]
    else:
        colour = GREEN if terminal_result == "Shield wins" else RED
        lines = [
            (terminal_result, font_heading, colour),
            ("R: restart episode", font_body, YELLOW),
        ]

    for text, font, colour in lines:
        draw_text(screen, text, font, colour, (x, y))
        y += 27
    return y

def draw_hud():
    panel = pygame.Rect(HUD_X, HUD_Y, HUD_WIDTH, HUD_HEIGHT)
    pygame.draw.rect(screen, PANEL, panel, border_radius=14)
    pygame.draw.rect(screen, PANEL_BORDER, panel, 2, border_radius=14)

    x = HUD_X + 25
    y = HUD_Y + 20

    if ai_shield is None:
        draw_text(screen, "GAMBITRL (Human v Human Mode)", font_title, WHITE, (x, y))
    else:
        draw_text(screen, "GAMBITRL (Human v AI Mode)", font_title, WHITE, (x, y))
    y += 55

    draw_text(screen, PHASE_NAMES[state.phase], font_heading, GREEN, (x, y))
    y += 40

    draw_text(screen, "BASE INTEGRITY", font_small, MUTED, (x, y))
    draw_text(screen, f"{max(0, state.base_health)} / {state.base_max_health}",
              font_small, WHITE, (HUD_X + HUD_WIDTH - 90, y))
    draw_health_bar(x, y + 20, HUD_WIDTH - 50, 12, state.base_health, state.base_max_health)
    y += 55

    draw_text(screen, "BUDGETS", font_heading, WHITE, (x, y))
    y += 30
    draw_text(screen, f"Shield: {state.shield_budget} coins", font_body, FLASH_COLOUR, (x, y))
    draw_text(screen, f"Intruder: {state.intruder_budget} coins", font_body,
              INTRUDER_COLOUR, (HUD_X + 285, y))
    y += 27
    draw_text(screen, f"Intruder spending this wave: {state.wave_spending} / {state.wave_spending_cap}",
              font_small, MUTED, (x, y))
    y += 38

    draw_text(screen, "DEPLOYMENT / STATUS", font_heading, WHITE, (x, y))
    y = draw_phase_controls(x, y + 30) + 25

    draw_text(screen, "LAST EVENT", font_heading, WHITE, (x, y))
    draw_wrapped(last_message, x, y + 30, HUD_WIDTH - 55)

def draw_frame():
    screen.fill(BACKGROUND)
    draw_text(screen, "GambitRL", font_title, WHITE, (BOARD_X, 45))
    draw_text(screen, "A budgeted defense game", font_body, MUTED, (BOARD_X, 82))
    draw_board()
    draw_legend()
    draw_hud()
    pygame.display.flip()

def deploy_selected_tower(tower_name):
    global last_message

    if selected_cell is None:
        last_message = "Select a board cell first."
        return

    success, result = deploy_tower(state, tower_name, selected_cell)
    last_message = f"{tower_name} deployed at {selected_cell}." if success else str(result)

def deploy_selected_intruder():
    global last_message

    success, result = deploy_intruder(state, "Melee", selected_route)
    last_message = (f"Melee intruder deployed on Route {selected_route + 1}."
                    if success else str(result))

def begin_combat():
    global last_message, combat_elapsed_ms

    if not state.intruders:
        last_message = "Deploy at least one unit before launching the wave."
        return

    state.phase = Phase.WAVE_RESOLUTION
    combat_elapsed_ms = 0
    last_message = "Wave launched! Towers fire before intruders act."

def resolve_one_combat_tick():
    """Advance one tick using the same combat_tick the simulator uses."""
    global last_message

    if state.phase != Phase.WAVE_RESOLUTION:
        return

    if combat_tick(state, combat_rng):
        return

    state.phase = Phase.EPISODE_STATUS
    if state.base_health <= 0:
        last_message = "The base has been destroyed!"
    else:
        last_message = "All intruders have been eliminated or reached the base."

def advance_after_wave():
    global last_message, terminal_result

    success, message = start_next_wave(state)

    if success:
        last_message = f"Wave {state.wave_number} begins. Deploy your defenses."
    else:
        terminal_result = message
        last_message = message

def restart_episode():
    global state, combat_rng, selected_cell, selected_route
    global last_message, combat_elapsed_ms, terminal_result

    state = GameState(routes, obstacles)
    combat_rng = random.Random(COMBAT_SEED)
    selected_cell = None
    selected_route = 0
    combat_elapsed_ms = 0
    terminal_result = None
    last_message = "New episode started. Deploy your towers."

def handle_key(key):
    global selected_route, last_message, fast_combat

    if state.phase == Phase.SHIELD_DEPLOYMENT:
        if ai_shield is not None:
            return
        if key == pygame.K_1:
            deploy_selected_tower("Flash")
        elif key == pygame.K_2:
            deploy_selected_tower("Tank")
        elif key == pygame.K_RETURN:
            state.phase = Phase.INTRUDER_DEPLOYMENT
            last_message = "Choose a route and deploy your intruders."

    elif state.phase == Phase.INTRUDER_DEPLOYMENT:
        if key in (pygame.K_1, pygame.K_2, pygame.K_3):
            selected_route = key - pygame.K_1
            last_message = f"Route {selected_route + 1} selected."
        elif key == pygame.K_m:
            deploy_selected_intruder()
        elif key == pygame.K_RETURN:
            begin_combat()

    elif state.phase == Phase.WAVE_RESOLUTION:
        if key == pygame.K_SPACE:
            fast_combat = not fast_combat
            last_message = "Fast combat enabled." if fast_combat else "Normal combat speed enabled."

    elif state.phase == Phase.EPISODE_STATUS:
        if key == pygame.K_RETURN:
            advance_after_wave()

    elif state.phase == Phase.TERMINAL:
        if key == pygame.K_r:
            restart_episode()

def main():
    global selected_cell, combat_elapsed_ms, AI_ELAPSED_MS    
    running = True
    while running:
        dt = clock.tick(60)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                board = pygame.Rect(BOARD_X, BOARD_Y, BOARD_WIDTH, BOARD_HEIGHT)
                if board.collidepoint(event.pos):
                    col = (event.pos[0] - BOARD_X) // CELL_SIZE
                    row = (event.pos[1] - BOARD_Y) // CELL_SIZE
                    selected_cell = (row, col)

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                else:
                    handle_key(event.key)

        if state.phase == Phase.WAVE_RESOLUTION:
            combat_elapsed_ms += dt
            interval = FAST_COMBAT_INTERVAL_MS if fast_combat else COMBAT_INTERVAL_MS
            while combat_elapsed_ms >= interval and state.phase == Phase.WAVE_RESOLUTION:
                combat_elapsed_ms -= interval
                resolve_one_combat_tick()

        if ai_shield is not None and state.phase == Phase.SHIELD_DEPLOYMENT:
            AI_ELAPSED_MS += dt
            if AI_ELAPSED_MS >= AI_INTERVAL_MS:
                AI_ELAPSED_MS = 0
                ai_action(state)
        else:
            AI_ELAPSED_MS = 0
        draw_frame()

    pygame.quit()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play GambitRL")
    parser.add_argument("--agent", type=int, default=None,
                        help="seed of a trained Shield in models/ (omit for two human players)")
    args = parser.parse_args()

    if args.agent is not None:
        ai_shield = load_learned_shield(args.agent, state)
        
    main()
