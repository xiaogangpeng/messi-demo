// The futsal court shared by the renderer (js/main.js) and the simulation worker (js/worker.js).
// 40 x 20 m court with the studio renders' regulation goal (goal.blend, 7.32 x 2.44 m mouth, as the Ronaldo showcase put
// it in the futsal court); we attack the goal on the line x = GOAL_X. Boards stand WALL_OFF behind the far touchline and
// END_WALL_OFF behind both goal lines (the net is ~2.5 m deep; teaser_render.py --end_wall_off 3); the camera side is open.
// The training scene had no goal and no walls: the worker adds only ball rules (bounce off the boards, stop in the net).
export const GOAL_X = 14, GOAL_W = 7.32, GOAL_H = 2.44, NET_D = 2.0;
export const COURT_L = 40, COURT_W = 20, WALL_OFF = 2.0, END_WALL_OFF = 3.0, BOARD_T = 0.12, BALL_R = 0.1127;
export const PENALTY_D = 11;   // regulation spot; also the shoot task's own goal distance (launch_goal_distance 11 m, 2.44 m)
export const X_FAR = GOAL_X - COURT_L, X_MID = GOAL_X - COURT_L / 2;
export const ARENA = { x0: X_FAR - END_WALL_OFF, x1: GOAL_X + END_WALL_OFF, y1: COURT_W / 2 + WALL_OFF };
