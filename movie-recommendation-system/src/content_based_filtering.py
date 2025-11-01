# -*- coding: utf-8 -*-
"""
Movie Recommendation System - Content-Based Filtering Module
Recommends movies based on genre, director, actors, and other content features
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel
import pickle
import os

class ContentBasedFiltering:
    def __init__(self, movies_df, ratings_df=None):
        """
        Initialize Content-Based Filtering
        
        Args:
            movies_df: DataFrame with movie information
            ratings_df: Optional DataFrame with ratings
        """
        self.movies = movies_df.copy()
        self.ratings = ratings_df
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.movie_indices = None
        
    def prepare_content_features(self):
        """Prepare content features for movies"""
        print("\n" + "="*60)
        print("PREPARING CONTENT FEATURES")
        print("="*60)
        
        # Create a combined feature column
        # Combine genres, title for content-based filtering
        self.movies['content_features'] = (
            self.movies['genres'].fillna('') + ' ' +
            self.movies['clean_title'].fillna('').str.lower()
        )
        
        # Remove special characters and extra spaces
        self.movies['content_features'] = self.movies['content_features'].str.replace('[^a-zA-Z0-9 ]', '', regex=True)
        self.movies['content_features'] = self.movies['content_features'].str.strip()
        
        print(f"[SUCCESS] Content features prepared for {len(self.movies)} movies")
        
    def compute_tfidf_matrix(self):
        """Compute TF-IDF matrix for content features"""
        print("\nComputing TF-IDF matrix...")
        
        if 'content_features' not in self.movies.columns:
            self.prepare_content_features()
        
        # Create TF-IDF vectorizer
        tfidf = TfidfVectorizer(
            stop_words='english',
            max_features=5000,
            ngram_range=(1, 2)
        )
        
        # Fit and transform
        self.tfidf_matrix = tfidf.fit_transform(self.movies['content_features'])
        
        print(f"[SUCCESS] TF-IDF matrix shape: {self.tfidf_matrix.shape}")
        
        return self.tfidf_matrix
    
    def compute_similarity_matrix(self):
        """Compute cosine similarity matrix"""
        print("\nComputing similarity matrix...")
        
        if self.tfidf_matrix is None:
            self.compute_tfidf_matrix()
        
        # Compute cosine similarity
        self.cosine_sim = linear_kernel(self.tfidf_matrix, self.tfidf_matrix)
        
        # Create movie index mapping
        self.movie_indices = pd.Series(
            self.movies.index,
            index=self.movies['title']
        ).drop_duplicates()
        
        print(f"[SUCCESS] Similarity matrix computed: {self.cosine_sim.shape}")
        
        return self.cosine_sim
    
    def get_content_recommendations(self, movie_title, n_recommendations=10):
        """
        Get movie recommendations based on content similarity
        
        Args:
            movie_title: Title of the movie
            n_recommendations: Number of recommendations to return
        """
        if self.cosine_sim is None:
            self.compute_similarity_matrix()
        
        # Find movie index
        try:
            idx = self.movie_indices[movie_title]
        except KeyError:
            # Try fuzzy matching
            possible_matches = self.movies[
                self.movies['title'].str.contains(movie_title, case=False, na=False)
            ]
            if len(possible_matches) > 0:
                print(f"[INFO] Did you mean: {possible_matches['title'].iloc[0]}?")
                idx = possible_matches.index[0]
            else:
                print(f"[WARNING] Movie '{movie_title}' not found!")
                return None
        
        # Get similarity scores
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        
        # Sort by similarity
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # Get top similar movies (excluding itself)
        sim_scores = sim_scores[1:n_recommendations+1]
        
        # Get movie indices
        movie_indices = [i[0] for i in sim_scores]
        similarity_scores = [i[1] for i in sim_scores]
        
        # Get movie details
        recommendations = self.movies.iloc[movie_indices][
            ['movieId', 'title', 'genres', 'avg_rating', 'num_ratings']
        ].copy()
        recommendations['similarity_score'] = similarity_scores
        recommendations['similarity_score'] = recommendations['similarity_score'].round(4)
        
        return recommendations
    
    def get_genre_based_recommendations(self, user_id, n_recommendations=10):
        """
        Get recommendations based on user's preferred genres
        
        Args:
            user_id: Target user ID
            n_recommendations: Number of recommendations to return
        """
        if self.ratings is None:
            print("[WARNING] Ratings data not provided!")
            return None
        
        # Get user's rated movies
        user_ratings = self.ratings[self.ratings['userId'] == user_id]
        
        if len(user_ratings) == 0:
            print(f"[WARNING] User {user_id} has no ratings!")
            return None
        
        # Get user's favorite movies (rating >= 4)
        favorite_movies = user_ratings[user_ratings['rating'] >= 4]['movieId'].values
        
        # Get genres from favorite movies
        favorite_movie_data = self.movies[self.movies['movieId'].isin(favorite_movies)]
        
        # Count genre preferences
        genre_counts = {}
        for genres in favorite_movie_data['genres']:
            for genre in str(genres).split('|'):
                genre = genre.strip()
                if genre and genre != 'nan':
                    genre_counts[genre] = genre_counts.get(genre, 0) + 1
        
        if not genre_counts:
            print("[WARNING] No genre preferences found!")
            return None
        
        # Get top preferred genres
        top_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        preferred_genres = [g[0] for g in top_genres]
        
        print(f"[INFO] User's preferred genres: {preferred_genres}")
        
        # Get movies not rated by user with preferred genres
        rated_movie_ids = user_ratings['movieId'].values
        unrated_movies = self.movies[~self.movies['movieId'].isin(rated_movie_ids)].copy()
        
        # Score movies based on genre match
        def genre_match_score(genres):
            if pd.isna(genres):
                return 0
            genre_list = genres.split('|')
            score = sum(1 for g in genre_list if g in preferred_genres)
            return score
        
        unrated_movies['genre_score'] = unrated_movies['genres'].apply(genre_match_score)
        
        # Filter movies with at least one matching genre
        unrated_movies = unrated_movies[unrated_movies['genre_score'] > 0]
        
        # Sort by genre score and average rating
        unrated_movies['combined_score'] = (
            unrated_movies['genre_score'] * 0.6 +
            unrated_movies['avg_rating'] / 5 * 0.4
        )
        
        # Get top recommendations
        recommendations = unrated_movies.sort_values(
            'combined_score', ascending=False
        ).head(n_recommendations)
        
        return recommendations[['movieId', 'title', 'genres', 'avg_rating', 'num_ratings', 'genre_score']]
    
    def hybrid_recommendations(self, user_id, movie_title=None, n_recommendations=10):
        """
        Hybrid approach: combines content-based and user preferences
        
        Args:
            user_id: Target user ID
            movie_title: Optional seed movie title
            n_recommendations: Number of recommendations to return
        """
        recommendations = []
        
        # Get genre-based recommendations
        genre_recs = self.get_genre_based_recommendations(user_id, n_recommendations)
        
        if genre_recs is not None and len(genre_recs) > 0:
            recommendations.append(genre_recs)
        
        # If movie title provided, get content-based recommendations
        if movie_title:
            content_recs = self.get_content_recommendations(movie_title, n_recommendations)
            if content_recs is not None:
                recommendations.append(content_recs)
        
        if not recommendations:
            return None
        
        # Combine and remove duplicates
        combined = pd.concat(recommendations, ignore_index=True)
        combined = combined.drop_duplicates(subset=['movieId'])
        
        return combined.head(n_recommendations)
    
    def save_model(self, path=r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\models\\'):
        """Save content-based model components"""
        os.makedirs(path, exist_ok=True)
        
        if self.tfidf_matrix is not None:
            with open(os.path.join(path, 'tfidf_matrix.pkl'), 'wb') as f:
                pickle.dump(self.tfidf_matrix, f)
        
        if self.cosine_sim is not None:
            with open(os.path.join(path, 'cosine_similarity.pkl'), 'wb') as f:
                pickle.dump(self.cosine_sim, f)
        
        if self.movie_indices is not None:
            self.movie_indices.to_pickle(os.path.join(path, 'movie_indices.pkl'))
        
        print(f"[SUCCESS] Content-based model saved to {path}")


if __name__ == "__main__":
    print("="*60)
    print("CONTENT-BASED FILTERING - TRAINING")
    print("="*60)
    
    # Load data
    movies = pd.read_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_movies.csv')
    ratings = pd.read_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_ratings.csv')
    
    print(f"Loaded {len(movies)} movies and {len(ratings)} ratings")
    
    # Initialize content-based filtering
    cbf = ContentBasedFiltering(movies, ratings)
    
    # Prepare features and compute similarity
    cbf.prepare_content_features()
    cbf.compute_similarity_matrix()
    
    # Example 1: Get similar movies
    print("\n" + "="*60)
    print("CONTENT-BASED RECOMMENDATIONS")
    print("="*60)
    print("Movies similar to 'Toy Story (1995)':")
    similar_movies = cbf.get_content_recommendations('Toy Story (1995)', n_recommendations=10)
    if similar_movies is not None:
        print(similar_movies.to_string(index=False))
    
    # Example 2: Genre-based recommendations for a user
    print("\n" + "="*60)
    print("GENRE-BASED RECOMMENDATIONS (User 1)")
    print("="*60)
    genre_recs = cbf.get_genre_based_recommendations(user_id=1, n_recommendations=10)
    if genre_recs is not None:
        print(genre_recs.to_string(index=False))
    
    # Save model
    cbf.save_model()
    
    print("\n" + "="*60)
    print("[SUCCESS] CONTENT-BASED FILTERING COMPLETE!")
    print("="*60)