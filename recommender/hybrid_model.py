import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def get_similar_users(target_user, USER_PROFILES, k=10):
    target_vector = USER_PROFILES[target_user].reshape(1, -1)

    similarities = {}

    for uid, vector in USER_PROFILES.items():
        if uid == target_user:
            continue
        sim = cosine_similarity(target_vector, vector.reshape(1, -1))[0][0]
        similarities[uid] = sim

    sorted_users = sorted(similarities.items(), key=lambda x: x[1], reverse=True)

    return [uid for uid, _ in sorted_users[:k]]


def get_candidate_movies(target_user, similar_users, USER_SEQUENCES, MOVIE_VECTORS):
    watched = set(movie_id for movie_id, _ in USER_SEQUENCES[target_user])

    candidates = set()

    for uid in similar_users:
        for movie_id, _ in USER_SEQUENCES[uid]:
            if movie_id not in watched and movie_id in MOVIE_VECTORS:
                candidates.add(movie_id)

    return list(candidates)


def rank_movies(target_user, candidates, USER_SEQUENCES, MOVIE_VECTORS):
    watched_movies = [
        movie_id for movie_id, _ in USER_SEQUENCES[target_user]
        if movie_id in MOVIE_VECTORS
    ]

    if not watched_movies:
        return []

    user_movie_vector = np.mean(
        [MOVIE_VECTORS[m] for m in watched_movies],
        axis=0
    ).reshape(1, -1)

    scores = {}

    for movie_id in candidates:
        movie_vector = MOVIE_VECTORS[movie_id].reshape(1, -1)
        score = cosine_similarity(user_movie_vector, movie_vector)[0][0]
        scores[movie_id] = score

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return ranked


def recommend(target_user, USER_PROFILES, USER_SEQUENCES, MOVIE_VECTORS,
              k_users=10, top_n=10):

    similar_users = get_similar_users(target_user, USER_PROFILES, k=k_users)

    candidates = get_candidate_movies(
        target_user, similar_users, USER_SEQUENCES, MOVIE_VECTORS
    )

    ranked = rank_movies(
        target_user, candidates, USER_SEQUENCES, MOVIE_VECTORS
    )

    return ranked[:top_n]
