"""Reconcile synthetic year-five equity NPV by each model's own risk bands."""
import csv
from lending_lab import Contract, evaluate, load, MODELS, ROOT

def main():
    _, year, _, probs = load()
    with (ROOT / 'strategy_lab/portfolios.csv').open(encoding='utf-8-sig') as source:
        tuned = {r['model']: r for r in csv.DictReader(source) if r['case'] == 'Tuned'}
    for model, p in zip(MODELS, probs):
        approved = p[(year == 5) & (p <= float(tuned[model]['cutoff']))]
        if len(approved) != int(tuned[model]['loans']):
            raise ValueError('Rebuild strategy outputs')
        total = 0
        for low, high in [(0, .03), (.03, .06), (.06, 1.01)]:
            band = approved[(approved >= low) & (approved < high)]
            if not len(band):
                continue
            result = evaluate(band, Contract())[1]
            total += result['npv']
            print(model, f'{low:.0%} upwards', len(band), round(result['per_loan'], 2))
        if abs(total - evaluate(approved, Contract())[1]['npv']) > .01:
            raise ValueError('Segment NPV does not reconcile')

if __name__ == '__main__':
    main()
