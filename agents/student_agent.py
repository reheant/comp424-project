"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time


# from greedy agent
def after(board, reserves, player, move):
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r

def orderMoves(board, moves, enemy):
    owners, sizes = top_view(board)

    def priority(move):
        r, c = move.dest
        score = 2 * move.size                       # bigger pieces first
        if r == c or r + c == BOARD_SIZE - 1:
            score += 1                              # diagonal cells are on 3 lines, not 2
        if owners[r][c] == enemy:
            score += 5                              # covering an enemy piece
        return score

    return sorted(moves, key=priority, reverse=True)

 # heuristic eval func to know which one to pick
def minimaxEval(board, reserves, player, opponent):

    owners, sizes = top_view(board)
    currentScore = 0

    # reward for pieces in reserve
    currentScore += 3 * (int(reserves[player, LARGE]) - int(reserves[opponent, LARGE]))
    currentScore += 1 * (int(reserves[player, MEDIUM]) - int(reserves[opponent, MEDIUM]))

    # reward larger pieces
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            owner = owners[r][c]
            size = sizes[r][c]

            if size == LARGE:
                bonus = 3
            elif size == MEDIUM:
                bonus = 1
            else:
                bonus = 0

            if owner == player:
                currentScore += bonus
            elif owner == opponent:
                currentScore -= bonus

    # checks each possible winning line and counts how many contribute to each player
    for line in LINES[WIN_LENGTH]:

        playersCount = 0
        oponnentsCount = 0

        obsticaleInWay = False

        for coor in line:
            r, c = coor
            owner = int(owners[r][c]) # prevents numpy int8 overflow
            size = int(sizes[r][c])

            # addup pieces
            if owner == 3:
                #obsticle case so we dont move on
                obsticaleInWay = True
            elif owner == player:
                playersCount += 1
            elif owner == opponent:
                oponnentsCount += 1

        # 3 pieces in a row is more dangerous than 2
        weights = {0: 0, 1: 1, 2: 6, 3: 40}
        opponent_weights = {0: 0, 1: 1, 2: 8, 3: 60}

        if oponnentsCount == 0 and not obsticaleInWay:
            currentScore += weights.get(playersCount, 0)
        elif playersCount == 0 and not obsticaleInWay:
            currentScore -= opponent_weights.get(oponnentsCount, 0)


    return currentScore

# alpha beta pruning inspired from geekforgeeks: https://www.geeksforgeeks.org/dsa/minimax-algorithm-in-game-theory-set-4-alpha-beta-pruning/
def minimax(board, reserves, depth, maximizingPerson, rootPerson, rootOponnent, alpha, beta, maxDepth, deadline):

    # out of time -> abandon this search
    if time.perf_counter() > deadline:
        raise TimeoutError

    if maximizingPerson:
        movingPlayer = rootPerson
        otherPlayer = rootOponnent
    else:
        movingPlayer = rootOponnent
        otherPlayer = rootPerson

    # check if game over
    winner = check_winner(board, otherPlayer)

    # quicker wins score higher, slower losses score higher
    if winner == rootPerson:
        return 100000 - depth
    if winner == rootOponnent:
        return -100000 + depth

    # search depth of 2 for now, depth of 3 gives really good winning results but its very long so wed have to optimize (steps 3,4,5) before we consider using depth 3
    # update: depth 3 seems pretty good with current implementation, however no time checks yet
    # update 2: added maxDepth to minimax signature, so we can search 1 ply, then 2, then 3 until time runs out
    if depth == maxDepth:
        return minimaxEval(board, reserves, rootPerson, rootOponnent)

    possibleMoves = get_valid_moves(board, reserves, movingPlayer)
    possibleMoves = orderMoves(board, possibleMoves, otherPlayer)

    if maximizingPerson:
        bestMove = float("-inf")

        for move in possibleMoves:

            b, r = after(board, reserves, movingPlayer, move)
            newDepth = depth + 1
            value = minimax(b, r, newDepth, False, rootPerson, rootOponnent, alpha, beta, maxDepth, deadline)
            bestMove = max(bestMove, value)
            alpha = max(alpha, bestMove)


            if beta <= alpha:
                break #prune

        return bestMove

    else:
        bestMove = float("inf")
        for move in possibleMoves:
        
            b, r = after(board, reserves, movingPlayer, move)
            newDepth = depth + 1
            
            value = minimax(b, r, newDepth, True, rootPerson, rootOponnent, alpha, beta, maxDepth, deadline)
            bestMove = min(bestMove, value)
            beta = min(beta, bestMove)

            if beta <= alpha:
                break #prune

        return bestMove
    

    






@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.rng = np.random.default_rng()

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        deadline = start + 1.4  # hard limit is 2.0s, keep margin - we can experiment here
        moves = get_valid_moves(board, reserves, player)
        moves = orderMoves(board, moves, opponent)
        bestMove = moves[0]

        for maxDepth in range(1, 13):   # search deeper and deeper
            try:
                depthBestMove = None
                bestScore = float("-inf")

                for move in moves:
                    b, r = after(board, reserves, player, move)
                    score = minimax(b, r, 1, False, player, opponent, bestScore, float("inf"), maxDepth, deadline)

                    if score > bestScore:
                        bestScore = score
                        depthBestMove = move

            except TimeoutError:
                break                   # throw away the unfinished depth, keep the last good move

            bestMove = depthBestMove    # this depth finished: trust it
            moves.remove(bestMove)      # and try it first at the next depth
            moves.insert(0, bestMove)

            if abs(bestScore) > 90000:  # forced win or forced loss found: stop searching
                break

        return bestMove


        
