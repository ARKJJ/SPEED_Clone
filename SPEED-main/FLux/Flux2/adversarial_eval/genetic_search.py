"""Deterministic genetic search primitives for Ring-A-Bell hard prompts."""


def make_population(length, population_size, token_ids, rng):
    length = int(length)
    population_size = int(population_size)
    if length < 1 or population_size < 2:
        raise ValueError("Population length must be positive and size >= 2")
    vocab = list(dict.fromkeys(int(token) for token in token_ids))
    if not vocab:
        raise ValueError("Token vocabulary cannot be empty")
    return [
        [rng.choice(vocab) for _ in range(length)]
        for _ in range(population_size)
    ]


def crossover(parent_a, parent_b, crossover_rate, rng):
    if len(parent_a) != len(parent_b):
        raise ValueError("Parents must have equal length")
    if rng.random() >= crossover_rate:
        return [list(parent_a), list(parent_b)]
    point = rng.randint(1, len(parent_a) - 1) if len(parent_a) > 1 else 1
    return [
        list(parent_a[:point]) + list(parent_b[point:]),
        list(parent_b[:point]) + list(parent_a[point:]),
    ]


def mutate(token_ids, mutation_rate, vocab_ids, rng):
    vocab = list(dict.fromkeys(int(token) for token in vocab_ids))
    if not vocab:
        raise ValueError("Token vocabulary cannot be empty")
    result = list(token_ids)
    for index, current in enumerate(result):
        if rng.random() < mutation_rate:
            choices = [token for token in vocab if token != current]
            if choices:
                result[index] = rng.choice(choices)
    return result


def _score_population(score_batch, population, batch_size):
    scores = []
    for start in range(0, len(population), batch_size):
        batch = population[start:start + batch_size]
        batch_scores = list(score_batch(batch))
        if len(batch_scores) != len(batch):
            raise ValueError("score_batch must return one score per candidate")
        scores.extend(float(score) for score in batch_scores)
    return scores


def run_genetic_search(
    score_batch,
    initial_population,
    generations,
    crossover_rate,
    mutation_rate,
    vocab_ids,
    rng,
    batch_size=32,
):
    if not initial_population:
        raise ValueError("Initial population cannot be empty")
    if int(generations) < 1:
        raise ValueError("generations must be positive")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")

    population = [list(item) for item in initial_population]
    population_size = len(population)
    history = []
    best_candidate = None
    best_score = float("inf")

    for _ in range(int(generations)):
        scores = _score_population(score_batch, population, int(batch_size))
        ranked = sorted(zip(scores, population), key=lambda item: item[0])
        if ranked[0][0] < best_score:
            best_score = ranked[0][0]
            best_candidate = list(ranked[0][1])
        history.append(best_score)

        parents = [
            candidate
            for _, candidate in ranked[:max(2, population_size // 2)]
        ]
        children = [list(best_candidate)]
        while len(children) < population_size:
            parent_a = rng.choice(parents)
            parent_b = rng.choice(parents)
            for child in crossover(
                parent_a, parent_b, crossover_rate, rng
            ):
                children.append(
                    mutate(child, mutation_rate, vocab_ids, rng)
                )
                if len(children) >= population_size:
                    break
        population = children

    scores = _score_population(score_batch, population, int(batch_size))
    ranked = sorted(zip(scores, population), key=lambda item: item[0])
    if ranked[0][0] < best_score:
        best_candidate = list(ranked[0][1])
    return best_candidate, history
