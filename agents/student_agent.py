"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

#from greedy agent
def after(board, reserves, player, move):
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r

#minimax alpha beta pruning inspired from geekforgeeks: https://www.geeksforgeeks.org/dsa/minimax-algorithm-in-game-theory-set-4-alpha-beta-pruning/

def minimaxEval(board, reserves, player, opponent):
    #just an eval func to know which one to pick

    owners, sizes = top_view(board)
    currentScore = 0

    for line in LINES[WIN_LENGTH]:

        playersCount = 0
        oponnentsCount = 0

        obsticaleInWay = False

        for coor in line:
            r, c = coor
            owner = owners[r][c]

            if owner == 3:
                #obsticle case so we dont move on
                obsticaleInWay = True
            elif owner == player:
                playersCount = playersCount + 1
            elif owner == opponent:
                oponnentsCount = oponnentsCount + 1


        if oponnentsCount == 0 and not obsticaleInWay: #simple eval for now (step 2), person B with step 4 would improuve this
            currentScore = currentScore + playersCount
        elif playersCount == 0 and not obsticaleInWay:
            currentScore = currentScore - oponnentsCount


    return currentScore


def minimax(board, reserves, depth, maximizingPerson, rootPerson, rootOponnent, alpha, beta):

    if maximizingPerson:
        movingPlayer = rootPerson
        otherPlayer = rootOponnent
    else:
        movingPlayer = rootOponnent
        otherPlayer = rootPerson

    winner = check_winner(board, otherPlayer)

    if winner == rootPerson:
        return float("inf")
    if winner == rootOponnent:
        return float("-inf")

    if depth == 2: #search depth of 2 for now, depth of 3 gives really good winning results but its very long so wed have to optimize (steps 3,4,5) before we consider using depth 3
        return minimaxEval(board, reserves, rootPerson, rootOponnent)

    possibleMoves = get_valid_moves(board, reserves, movingPlayer)

    if maximizingPerson:
        bestMove = float("-inf")

        for move in possibleMoves:

            b, r = after(board, reserves, movingPlayer, move)
            newDepth = depth + 1
            value = minimax(b, r, newDepth, False, rootPerson, rootOponnent, alpha, beta)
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
            
            value = minimax(b, r, newDepth, True, rootPerson, rootOponnent, alpha, beta)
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

        moves = get_valid_moves(board, reserves, player)
        safe = []
        bestMove = moves[0]

        bestScore = float("-inf")


        for move in moves:

            b, r = after(board, reserves, player, move)

            score = minimax(b,r,1,False,player,opponent, bestScore, float("inf"))

            if score > bestScore:

                bestScore = score

                bestMove = move

        return bestMove


        
