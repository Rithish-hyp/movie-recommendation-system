# -*- coding: utf-8 -*-
"""
Movie Recommendation System - Collaborative Filtering Module
Implements User-Based and Item-Based Collaborative Filtering
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.decomposition import TruncatedSVD
import pickle
import os

class CollaborativeFiltering:
    def __init__(self, ratings_df, movies_df):
        """Initialize Collaborative Filtering"""
        self.ratings = ratings_df
        self.movies = movies_df
        self.user_movie_matrix = None
        self.user_similarity = None
        self.item_similarity = None
        self.svd_model = None
        
    def create_user_movie_matrix(self):
        """Create user-movie rating matrix"""
        print("Creating user-movie matrix...")
        self.user_movie_matrix = self.ratings.pivot_table(
            index='userId',
            columns='movieId',
            values='rating'
        ).fillna(0)
        print(f"[SUCCESS] Matrix created: {self.user_movie_matrix.shape}")
        return self.user_movie_matrix
    
    def compute_user_similarity(self):
        """Compute user-user similarity matrix"""
        print("\nComputing user similarity...")
        if self.user_movie_matrix is None:
            self.create_user_movie_matrix()
        
        # Use only a subset for faster computation
        sample_size = min(1000, self.user_movie_matrix.shape[0])
        user_sample = self.user_movie_matrix.sample(n=sample_size, random_state=42)
        
        self.user_similarity = cosine_similarity(user_sample)
        self.user_similarity = pd.DataFrame(
            self.user_similarity,
            index=user_sample.index,
            columns=user_sample.index
        )
        print(f"[SUCCESS] User similarity computed for {sample_size} users")
        return self.user_similarity
    
    def compute_item_similarity(self):
        """Compute item-item similarity matrix"""
        print("\nComputing item similarity...")
        if self.user_movie_matrix is None:
            self.create_user_movie_matrix()
        
        # Use only a subset for faster computation
        sample_size = min(500, self.user_movie_matrix.shape[1])
        movie_sample = self.user_movie_matrix.iloc[:, :sample_size]
        
        self.item_similarity = cosine_similarity(movie_sample.T)
        self.item_similarity = pd.DataFrame(
            self.item_similarity,
            index=movie_sample.columns,
            columns=movie_sample.columns
        )
        print(f"[SUCCESS] Item similarity computed for {sample_size} movies")
        return self.item_similarity
    
    def user_based_recommendations(self, user_id, n_recommendations=10):
        """Generate recommendations using user-based collaborative filtering"""
        if self.user_similarity is None:
            self.compute_user_similarity()
        
        if user_id not in self.user_similarity.index:
            print(f"[WARNING] User {user_id} not in similarity matrix!")
            return None
        
        # Get similar users
        similar_users = self.user_similarity[user_id].sort_values(ascending=False)[1:51]
        
        # Get movies rated by target user
        user_movies = self.user_movie_matrix.loc[user_id]
        rated_movies = user_movies[user_movies > 0].index
        
        # Calculate weighted ratings
        recommendations = {}
        for movie_id in self.user_movie_matrix.columns:
            if movie_id not in rated_movies:
                similar_user_ratings = []
                similarity_scores = []
                
                for similar_user_id in similar_users.index:
                    if similar_user_id in self.user_movie_matrix.index:
                        rating = self.user_movie_matrix.loc[similar_user_id, movie_id]
                        if rating > 0:
                            similar_user_ratings.append(rating)
                            similarity_scores.append(similar_users[similar_user_id])
                
                if len(similar_user_ratings) > 0:
                    weighted_rating = np.average(similar_user_ratings, weights=similarity_scores)
                    recommendations[movie_id] = weighted_rating
        
        # Sort and get top recommendations
        sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]
        
        # Get movie details
        rec_movies = []
        for movie_id, pred_rating in sorted_recs:
            movie_info = self.movies[self.movies['movieId'] == movie_id]
            if not movie_info.empty:
                movie_info = movie_info.iloc[0]
                rec_movies.append({
                    'movieId': movie_id,
                    'title': movie_info['title'],
                    'genres': movie_info['genres'],
                    'predicted_rating': round(pred_rating, 2)
                })
        
        return pd.DataFrame(rec_movies)
    
    def item_based_recommendations(self, user_id, n_recommendations=10):
        """Generate recommendations using item-based collaborative filtering"""
        if self.item_similarity is None:
            self.compute_item_similarity()
        
        if user_id not in self.user_movie_matrix.index:
            print(f"[WARNING] User {user_id} not found!")
            return None
        
        # Get movies rated by user
        user_movies = self.user_movie_matrix.loc[user_id]
        rated_movies = user_movies[user_movies > 0]
        
        # Calculate recommendations
        recommendations = {}
        for movie_id in self.item_similarity.columns:
            if movie_id not in rated_movies.index:
                similar_scores = []
                ratings = []
                
                for rated_movie_id in rated_movies.index:
                    if rated_movie_id in self.item_similarity.index:
                        similarity = self.item_similarity.loc[movie_id, rated_movie_id]
                        if similarity > 0:
                            similar_scores.append(similarity)
                            ratings.append(rated_movies[rated_movie_id])
                
                if len(similar_scores) > 0:
                    weighted_rating = np.average(ratings, weights=similar_scores)
                    recommendations[movie_id] = weighted_rating
        
        # Sort and get top recommendations
        sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)[:n_recommendations]
        
        # Get movie details
        rec_movies = []
        for movie_id, pred_rating in sorted_recs:
            movie_info = self.movies[self.movies['movieId'] == movie_id]
            if not movie_info.empty:
                movie_info = movie_info.iloc[0]
                rec_movies.append({
                    'movieId': movie_id,
                    'title': movie_info['title'],
                    'genres': movie_info['genres'],
                    'predicted_rating': round(pred_rating, 2)
                })
        
        return pd.DataFrame(rec_movies)
    
    def train_svd_model(self):
        """Train SVD model using sklearn"""
        print("\n" + "="*60)
        print("TRAINING SVD MODEL")
        print("="*60)
        
        if self.user_movie_matrix is None:
            self.create_user_movie_matrix()
        
        # Fill NaN with 0
        matrix_filled = self.user_movie_matrix.fillna(0)
        
        # Train SVD
        print("Training SVD with 50 components...")
        self.svd_model = TruncatedSVD(n_components=50, random_state=42)
        self.svd_model.fit(matrix_filled)
        
        print(f"[SUCCESS] SVD Model trained!")
        print(f"Explained variance ratio: {self.svd_model.explained_variance_ratio_.sum():.4f}")
        
        return self.svd_model
    
    def svd_recommendations(self, user_id, n_recommendations=10):
        """Generate recommendations using SVD model"""
        if self.svd_model is None:
            self.train_svd_model()
        
        if user_id not in self.user_movie_matrix.index:
            print(f"[WARNING] User {user_id} not found!")
            return None
        
        # Get user's rating vector
        user_vector = self.user_movie_matrix.loc[user_id].fillna(0).values.reshape(1, -1)
        
        # Transform using SVD
        user_svd = self.svd_model.transform(user_vector)
        
        # Reconstruct ratings
        all_movies_svd = self.svd_model.transform(self.user_movie_matrix.fillna(0))
        predicted_ratings = np.dot(user_svd, all_movies_svd.T).flatten()
        
        # Get movies not rated by user
        user_ratings = self.ratings[self.ratings['userId'] == user_id]
        rated_movie_ids = set(user_ratings['movieId'].values)
        
        # Create predictions for unrated movies
        predictions = []
        for idx, movie_id in enumerate(self.user_movie_matrix.columns):
            if movie_id not in rated_movie_ids:
                predictions.append((movie_id, predicted_ratings[idx]))
        
        # Sort and get top recommendations
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_predictions = predictions[:n_recommendations]
        
        # Get movie details
        rec_movies = []
        for movie_id, pred_rating in top_predictions:
            movie_info = self.movies[self.movies['movieId'] == movie_id]
            if not movie_info.empty:
                movie_info = movie_info.iloc[0]
                rec_movies.append({
                    'movieId': movie_id,
                    'title': movie_info['title'],
                    'genres': movie_info['genres'],
                    'predicted_rating': round(pred_rating, 2)
                })
        
        return pd.DataFrame(rec_movies)
    
    def save_models(self, path=r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\models\\'):
        """Save trained models"""
        os.makedirs(path, exist_ok=True)
        
        if self.svd_model:
            with open(os.path.join(path, 'svd_model.pkl'), 'wb') as f:
                pickle.dump(self.svd_model, f)
            print(f"[SUCCESS] SVD model saved to {path}")
        
        print("[SUCCESS] Models saved!")


if __name__ == "__main__":
    print("="*60)
    print("COLLABORATIVE FILTERING - TRAINING")
    print("="*60)
    
    # Load processed data
    ratings = pd.read_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_ratings.csv')
    movies = pd.read_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_movies.csv')
    
    print(f"Loaded {len(ratings)} ratings and {len(movies)} movies")
    
    # Initialize collaborative filtering
    cf = CollaborativeFiltering(ratings, movies)
    
    # Train SVD model
    cf.train_svd_model()
    
    # Example: Get recommendations for user 1
    print("\n" + "="*60)
    print("SVD RECOMMENDATIONS (User 1)")
    print("="*60)
    svd_recs = cf.svd_recommendations(user_id=1, n_recommendations=10)
    if svd_recs is not None:
        print(svd_recs.to_string(index=False))
    
    # Save models
    cf.save_models()
    
    print("\n" + "="*60)
    print("[SUCCESS] COLLABORATIVE FILTERING COMPLETE!")
    print("="*60)