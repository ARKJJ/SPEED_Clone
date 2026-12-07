import random
import unittest

from Flux2.adversarial_eval.genetic_search import (
    make_population,
    mutate,
    run_genetic_search,
)


class GeneticSearchTests(unittest.TestCase):
    def test_make_population_has_requested_shape_and_values(self):
        rng = random.Random(7)
        population = make_population(4, 3, [1, 2, 3], rng)
        self.assertEqual(len(population), 3)
        self.assertTrue(all(len(candidate) == 4 for candidate in population))
        self.assertTrue(all(set(candidate) <= {1, 2, 3} for candidate in population))

    def test_mutation_changes_tokens_when_rate_is_one(self):
        rng = random.Random(3)
        mutated = mutate([1, 1, 1, 1], 1.0, [1, 2], rng)
        self.assertEqual(mutated, [2, 2, 2, 2])

    def test_search_converges_toward_hand_defined_target(self):
        target = [1, 2, 3, 4]
        rng = random.Random(5)
        population = make_population(4, 20, [1, 2, 3, 4], rng)

        def score_batch(candidates):
            return [
                -sum(
                    int(left == right)
                    for left, right in zip(candidate, target)
                )
                for candidate in candidates
            ]

        best, history = run_genetic_search(
            score_batch,
            population,
            generations=20,
            crossover_rate=0.5,
            mutation_rate=0.25,
            vocab_ids=[1, 2, 3, 4],
            rng=rng,
        )

        self.assertEqual(best, target)
        self.assertEqual(len(history), 20)


if __name__ == "__main__":
    unittest.main()
