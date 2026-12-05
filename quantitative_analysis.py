#!/usr/bin/env python3
"""
Prints fresh measurements only; writes no files and leaves agent source unchanged.
Default: 6 games PER opponent, in seat-swapped pairs. Each move keeps the agent's
original 1.4-second budget. Examples:
  python3.11 -B quantitative_analysis.py --games 30 --opponents random_agent
  python3.11 -B quantitative_analysis.py --games 2 --depth 2
Search instrumentation expects the current StudentAgent; changed hooks fail clearly.
These are local in-process diagnostics, not strict tournament measurements.
"""
import argparse
from collections import Counter
from pathlib import Path
import random
from statistics import mean, median
import sys
import time
import types

sys.dont_write_bytecode = True


def replace(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"StudentAgent changed; update measurement hook: {old!r}")
    return source.replace(old, new)


def fresh(depth=0):
    return dict(depth=depth, complete=False, value=None, nodes=0,
                leaves=Counter(), terminal=Counter(), cutoffs=0)


def make_module(variant="ordered"):
    """Observe an in-memory copy; experimental variants change one feature."""
    code = replace(SOURCE, '@register_agent("student_agent")', '')
    code = replace(code, '        raise TimeoutError',
                   '        raise TimeoutError\n    S["nodes"] += 1')
    code = replace(code, 'for maxDepth in range(1, 13):',
                   'for maxDepth in range(1, 13):\n            begin(maxDepth)')
    code = replace(code, '            bestMove = depthBestMove',
                   '            S["complete"] = True\n            S["value"] = bestScore\n            bestMove = depthBestMove')
    for expression in ('100000 - depth', '-100000 + depth',
                       'minimaxEval(board, reserves, rootPerson, rootOponnent)'):
        addition = '        S["leaves"][depth] += 1\n'
        if not expression.startswith('minimaxEval'):
            addition += '        S["terminal"][depth] += 1\n'
        code = replace(code, f'        return {expression}', addition + f'        return {expression}')
    code = replace(code, '            if beta <= alpha:',
                   '            if beta <= alpha:\n                S["cutoffs"] += 1', 2)
    if variant == 'unpruned':
        code = replace(code, 'if beta <= alpha:', 'if False:', 2)
    elif variant == 'symmetric':
        code = replace(code, 'opponent_weights = {0: 0, 1: 1, 2: 8, 3: 60}',
                       'opponent_weights = {0: 0, 1: 1, 2: 6, 3: 40}')
    elif variant == 'no_reserve':
        for weight, size in ((3, 'LARGE'), (1, 'MEDIUM')):
            code = replace(code, f'currentScore += {weight} * (int(reserves[player, {size}]) - int(reserves[opponent, {size}]))', 'pass')
    elif variant == 'no_visible':
        code = replace(code, 'currentScore += bonus', 'pass')
        code = replace(code, 'currentScore -= bonus', 'pass')
    module = types.ModuleType('measured_' + variant)
    module.S, module.iterations = fresh(), []
    def begin(depth):
        module.S = fresh(depth)
        module.iterations.append(module.S)
    module.begin = begin
    exec(compile(code, str(PROJECT / 'agents/student_agent.py'), 'exec'), module.__dict__)
    if variant == 'unordered':
        module.orderMoves = lambda board, moves, enemy: moves
    return module


def setup_counts():
    """Exact geometry and a matched-board reserve experiment, without games."""
    lines, openings = {}, set()
    for r in range(4):
        for c in range(4):
            kind = 'corner' if r in (0, 3) and c in (0, 3) else 'edge' if r in (0, 3) or c in (0, 3) else 'interior'
            lines[kind] = sum((r, c) not in line for line in helpers.LINES[4])
            for removed in range(3):
                b = np.zeros((4, 4, 3), dtype=np.int8)
                b[r, c] = constants.OBSTACLE
                reserves = np.zeros((3, 3), dtype=np.int8)
                reserves[1:] = constants.INITIAL_RESERVE
                reserves[1:, removed] -= 1
                openings.add(len(helpers.get_valid_moves(b, reserves, 1)))
    print('\nSETUPS: 48 configurations; opening legal actions:', sorted(openings))
    print('Available winning lines by obstacle:', lines)
    
    # Same legal history for all three reserves: each player places 2S, 2M, 2L.
    cells = [(r, c) for r in range(4) for c in range(4) if (r, c) != (1, 1)]
    counts = {}
    for removed, name in enumerate(('small', 'medium', 'large')):
        b = np.zeros((4, 4, 3), dtype=np.int8)
        b[1, 1] = constants.OBSTACLE
        reserves = np.zeros((3, 3), dtype=np.int8)
        reserves[1:] = constants.INITIAL_RESERVE
        reserves[1:, removed] -= 1
        for ply, dest in enumerate(cells[:12]):
            player = 1 + ply % 2
            helpers.execute_move(b, reserves, player, helpers.Move(None, dest, (ply // 2) % 3))
            if helpers.check_winner(b, player):
                raise ValueError('Reserve comparison reached a terminal position')
        counts[name] = len(helpers.get_valid_moves(b, reserves, 1))
    print('Same board after 12 plies, legal actions by removed size:', counts)


def play_games(module, games, opponents):
    rows, positions = [], {}
    class Measured(InProcessRunner):
        def start(self, seat, rules):
            super().start(seat, rules)
            self.agent = module.StudentAgent()
        def step(self, snapshot, player, opponent, hard_limit):
            b, r = snapshot
            moves = helpers.get_valid_moves(b, r, player)
            phase = 'opening' if self.world.ply < 8 else 'middle' if self.world.ply < 16 else 'late'
            positions.setdefault(phase, (b.copy(), r.copy(), player, phase))
            module.iterations = []
            result = super().step(snapshot, player, opponent, hard_limit)
            complete = [s for s in module.iterations if s['complete']]
            last = complete[-1] if complete else fresh()
            rows.append(dict(phase=phase, depth=last['depth'], attempted=module.iterations[-1]['depth'] if module.iterations else 0,
                breadth=len(moves), placements=sum(m.src is None for m in moves), reserve=int(r[player].sum()),
                seconds=result.agent_time, varied=len(last['leaves']) > 1,
                leaves=last['leaves'], terminal=last['terminal'], nodes=sum(s['nodes'] for s in module.iterations),
                cutoffs=sum(s['cutoffs'] for s in module.iterations)))
            return result
    for oi, opponent in enumerate(opponents):
        results, seats, strikes, forfeits = Counter(), {1: Counter(), 2: Counter()}, 0, 0
        first_row = len(rows)
        spec = str(PROJECT / 'agents/alphabeta_agent.py') if opponent == 'alphabeta_agent' else opponent
        if spec.endswith('.py') and not Path(spec).is_absolute():
            spec = str(PROJECT / spec)
        for game in range(games):
            seat, seed = 1 + game % 2, game // 2
            student, other = Measured('student_agent'), InProcessRunner(spec)
            p1, p2 = (student, other) if seat == 1 else (other, student)
            world = World(seed, p1, p2)
            student.world = world
            # Both seats of a pair use the same opponent RNG seed.
            rng = getattr(other.agent, 'rng', None)
            if isinstance(rng, np.random.Generator):
                other.agent.rng = np.random.default_rng(seed + oi * 1009)
            elif isinstance(rng, random.Random):
                rng.seed(seed + oi * 1009)
            record = world.play()
            outcome = 'D' if record.winner == 0 else 'W' if record.winner == seat else 'L'
            results[outcome] += 1
            seats[seat][outcome] += 1
            strikes += record.strikes[seat]
            forfeits += outcome == 'L' and record.reason in ('too_many_strikes', 'hard_timeout', 'crash', 'init_failed', 'init_timeout')
            print(f'{opponent}: {game+1}/{games} {outcome}, {record.plies} plies', flush=True)
            if record.load_error:
                raise ValueError(record.load_error)
        timings = [row['seconds'] for row in rows[first_row:]]
        print(f'  W/D/L: {results["W"]}/{results["D"]}/{results["L"]}; win={100*results["W"]/games:.1f}%; score={100*(results["W"]+.5*results["D"])/games:.1f}%')
        print(f'  Seats: P1 {dict(seats[1])}, P2 {dict(seats[2])}; strikes={strikes}; forfeits={forfeits}')
        print(f'  Step mean/max: {mean(timings):.4f}/{max(timings):.4f} seconds')
        if opponent == 'random_agent':
            print(f'  Laplace model forecast (W+1)/(N+2): {100*(results["W"]+1)/(games+2):.1f}% (prediction, not measured rate)')
    return rows, list(positions.values())


def print_search(rows):
    print('\nSEARCH:', len(rows), 'decisions; original 1.4-second budget')

    depths = [r['depth'] for r in rows]
    print(f'Completed-depth counts: {dict(sorted(Counter(depths).items()))}; mean={mean(depths):.2f}; median={median(depths):.2f}; range={min(depths)}-{max(depths)}')
    print('Attempted-depth counts:', dict(sorted(Counter(r['attempted'] for r in rows).items())))
    print(f'Final completed iterations with different leaf depths: {sum(r["varied"] for r in rows)}/{len(rows)}')

    leaves, terminal = Counter(), Counter()
    for row in rows:
        leaves.update(row['leaves'])
        terminal.update(row['terminal'])

    print('Final-iteration leaf-depth counts:', dict(sorted(leaves.items())))
    print('Terminal leaf-depth counts:', dict(sorted(terminal.items())))

    breadth = [r['breadth'] for r in rows]
    print(f'Legal breadth mean/median/range: {mean(breadth):.2f}, {median(breadth):.2f}, {min(breadth)}-{max(breadth)}')
    print('All-iteration nodes/cutoff events:', sum(r['nodes'] for r in rows), sum(r['cutoffs'] for r in rows))
    print('Phase definitions: opening plies 0-7; middle 8-15; late 16+')

    for phase in ('opening', 'middle', 'late'):
        group = [r for r in rows if r['phase'] == phase]
        if group:
            print(f'  {phase}: n={len(group)}, legal={mean(r["breadth"] for r in group):.2f}, placements={mean(r["placements"] for r in group):.2f}, relocations={mean(r["breadth"]-r["placements"] for r in group):.2f}, reserve={mean(r["reserve"] for r in group):.2f}')
        else:
            print(f'  {phase}: n=0 (not measured)')

    print('Depth 0 means no iteration completed; partial iterations are excluded from leaf-depth counts.')
    print('Ordering: 2*size + diagonal + 5*enemy_cover; size=0/1/2. Previous best root move goes first.')
    print('Line weights: own 1/6/40; opponent 1/8/60. Equal large reserve/visible bonuses cancel.')


def main():
    global PROJECT, SOURCE, np, helpers, constants, InProcessRunner, World
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--games', type=int, default=6, help='even number of games per opponent')
    parser.add_argument('--opponents', nargs='+', default=['random_agent', 'greedy_agent', 'alphabeta_agent'])
    parser.add_argument('--depth', type=int, default=3, help='fixed comparison depth; 0 skips comparisons')
    args = parser.parse_args()

    if args.games < 2 or args.games % 2 or not 0 <= args.depth <= 4 or 'human_agent' in args.opponents:
        parser.error('Use an even games count >=2, depth 0-4, and automatic opponents.')
    PROJECT = args.project.expanduser().resolve()
    if not (PROJECT / 'simulator.py').is_file():
        parser.error('Put this script beside simulator.py or pass --project PATH.')
    sys.path.insert(0, str(PROJECT))

    import numpy as np
    import constants
    constants.configure_rules(allow_moves=True, win_length=4)
    import helpers
    from runners import InProcessRunner
    from world import World

    SOURCE = (PROJECT / 'agents/student_agent.py').read_text()
    for expected in ('deadline = start + 1.4', 'weights = {0: 0, 1: 1, 2: 6, 3: 40}',
                     'score = 2 * move.size', 'score += 1', 'score += 5'):
        if expected not in SOURCE:
            raise ValueError('StudentAgent changed; update measurement descriptions/hooks.')
        
    variants = {name: make_module(name) for name in ('ordered', 'unordered', 'unpruned', 'symmetric', 'no_reserve', 'no_visible')}
    print(f'Local in-process measurements; Python {sys.version.split()[0]}; NumPy {np.__version__}')
    setup_counts()

    rows, positions = play_games(variants['ordered'], args.games, args.opponents)
    print_search(rows)
    if args.depth:
        print_comparisons(positions, args.depth, variants.__getitem__)

    print('\nHuman/classmate win rates: not measured. Heuristic move changes do not prove stronger play.')
    print('Agent source unchanged:', SOURCE == (PROJECT / 'agents/student_agent.py').read_text())


def print_comparisons(positions, depth, make_module):
    """Matched fixed-depth tests; timeout results never count as completed work."""
    import time
    from collections import Counter

    variants = ("ordered", "unordered", "unpruned", "symmetric", "no_reserve", "no_visible")
    results = []
    print(f"\nCONTROLLED COMPARISONS: depth {depth}, {len(positions)} shared positions")

    for board, reserves, player, phase in positions:
        row = {}
        for name in variants:
            module = make_module(name)
            module.S = {"nodes": 0, "leaves": Counter(), "terminal": Counter(), "cutoffs": 0}
            start = time.perf_counter()
            try:
                moves = module.orderMoves(board, module.get_valid_moves(board, reserves, player), 3-player)
                if not moves:
                    raise ValueError("Comparison position has no legal root move")
                best, choice = -float("inf"), moves[0]
                for move in moves:
                    b, r = module.after(board, reserves, player, move)
                    value = module.minimax(b, r, 1, False, player, 3-player,
                                           best, float("inf"), depth, start+10)
                    if value > best:
                        best, choice = value, move
                row[name] = (best, choice, module.S["nodes"], time.perf_counter()-start)
            except TimeoutError:
                row[name] = None

        complete = all(row[name] is not None for name in variants[:3])
        if complete and len({row[name][0] for name in variants[:3]}) != 1:
            raise RuntimeError("Pruning/ordering changed the fixed-depth minimax value")

        results.append(row)
        timed_out = [name for name in variants if row[name] is None]
        print(f"  {phase}: " + ("timed out: " + ", ".join(timed_out) if timed_out else "all variants completed"))

    matched = [row for row in results if all(row[name] is not None for name in variants[:3])]
    print(f"Efficiency comparison uses {len(matched)} fully matched positions.")

    if matched:
        nodes = {name: sum(row[name][2] for row in matched) for name in variants[:3]}
        for name in variants[:3]:
            seconds = sum(row[name][3] for row in matched)
            print(f"  {name}: {nodes[name]:,} nodes; {seconds:.3f} seconds total")
        if nodes["unpruned"]:
            print(f"  Pruning node reduction: {100*(1-nodes['ordered']/nodes['unpruned']):.2f}%")
        if nodes["unordered"]:
            print(f"  Ordering node reduction: {100*(1-nodes['ordered']/nodes['unordered']):.2f}%")
        print("  All matched pruning/ordering minimax values agree.")
    else:
        print("  Savings unavailable: no complete matched comparisons.")

    for name in variants[3:]:
        pairs = [row for row in results if row["ordered"] is not None and row[name] is not None]
        changes = sum(row[name][1] != row["ordered"][1] for row in pairs)
        print(f"  {name}: selected move changed {changes}/{len(pairs)} matched positions"
              if pairs else f"  {name}: no completed matched comparisons")
        
    print("Move changes measure sensitivity, not improved strength; ties can change the selected move.")
    return results


if __name__ == '__main__':
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error))
