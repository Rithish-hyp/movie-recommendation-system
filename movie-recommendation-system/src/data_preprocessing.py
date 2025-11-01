# -*- coding: utf-8 -*-
"""
Movie Recommendation System - Data Preprocessing Module
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self):
        self.movies = None
        self.ratings = None
        self.users = None
        self.merged_data = None
        
    def load_data(self):
        print("Loading datasets...")
        
        # Movies - MovieLens 1M format (:: delimiter)
        movies_file = r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\movies.csv'
        print(f"Loading movies from: {movies_file}")
        self.movies = pd.read_csv(movies_file, sep='::', engine='python', 
                                 names=['movieId', 'title', 'genres'], 
                                 encoding='latin-1')
        print(f"[SUCCESS] Movies loaded: {self.movies.shape[0]} movies")
        
        # Ratings - MovieLens 1M format (:: delimiter)
        ratings_file = r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\ratings.csv'
        print(f"Loading ratings from: {ratings_file}")
        self.ratings = pd.read_csv(ratings_file, sep='::', engine='python',
                                  names=['userId', 'movieId', 'rating', 'timestamp'])
        print(f"[SUCCESS] Ratings loaded: {self.ratings.shape[0]} ratings")
        
        # Users - MovieLens 1M format (:: delimiter)
        try:
            users_file = r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\users.csv'
            print(f"Loading users from: {users_file}")
            self.users = pd.read_csv(users_file, sep='::', engine='python',
                                    names=['userId', 'gender', 'age', 'occupation', 'zipcode'],
                                    encoding='latin-1')
            print(f"[SUCCESS] Users loaded: {self.users.shape[0]} users")
        except Exception as e:
            print(f"[WARNING] Users file error: {e}")
            
        return self.movies, self.ratings, self.users
    
    def explore_data(self):
        print("\n" + "="*60)
        print("MOVIES DATA")
        print("="*60)
        print(self.movies.head())
        print(f"\nMovies shape: {self.movies.shape}")
        print(f"Columns: {list(self.movies.columns)}")
        
        print("\n" + "="*60)
        print("RATINGS DATA")
        print("="*60)
        print(self.ratings.head())
        print(f"\nRatings shape: {self.ratings.shape}")
        print(f"Columns: {list(self.ratings.columns)}")
        
        if self.users is not None:
            print("\n" + "="*60)
            print("USERS DATA")
            print("="*60)
            print(self.users.head())
            print(f"\nUsers shape: {self.users.shape}")
            print(f"Columns: {list(self.users.columns)}")
        
        print("\n" + "="*60)
        print("STATISTICS")
        print("="*60)
        print(f"Unique users: {self.ratings['userId'].nunique()}")
        print(f"Unique movies: {self.ratings['movieId'].nunique()}")
        print(f"Rating range: {self.ratings['rating'].min()} to {self.ratings['rating'].max()}")
        print(f"Average rating: {self.ratings['rating'].mean():.2f}")
        
    def preprocess_data(self):
        print("\n" + "="*60)
        print("PREPROCESSING")
        print("="*60)
        
        # Extract genres into separate columns
        self.movies['genres_list'] = self.movies['genres'].str.split('|')
        
        # Extract year from title
        self.movies['year'] = self.movies['title'].str.extract(r'\((\d{4})\)', expand=False)
        self.movies['year'] = pd.to_numeric(self.movies['year'], errors='coerce')
        
        # Clean title (remove year)
        self.movies['clean_title'] = self.movies['title'].str.replace(r'\s*\(\d{4}\)', '', regex=True)
        
        # Merge movies and ratings
        self.merged_data = pd.merge(self.ratings, self.movies, on='movieId', how='left')
        
        # If users data exists, merge it too
        if self.users is not None:
            print("Merging user demographics...")
            self.merged_data = pd.merge(self.merged_data, self.users, on='userId', how='left')
            print(f"[SUCCESS] User demographics merged")
        
        # Calculate movie statistics
        movie_stats = self.ratings.groupby('movieId').agg({
            'rating': ['mean', 'count', 'std']
        }).reset_index()
        movie_stats.columns = ['movieId', 'avg_rating', 'num_ratings', 'std_rating']
        
        # Merge statistics back to movies
        self.movies = pd.merge(self.movies, movie_stats, on='movieId', how='left')
        
        # Fill NaN values
        self.movies['num_ratings'].fillna(0, inplace=True)
        self.movies['avg_rating'].fillna(self.ratings['rating'].mean(), inplace=True)
        self.movies['std_rating'].fillna(0, inplace=True)
        
        print("[SUCCESS] Preprocessing complete!")
        print(f"Merged data shape: {self.merged_data.shape}")
        return self.merged_data
    
    def get_user_movie_matrix(self):
        print("\n" + "="*60)
        print("USER-MOVIE MATRIX")
        print("="*60)
        user_movie_matrix = self.ratings.pivot_table(
            index='userId',
            columns='movieId',
            values='rating'
        )
        print(f"Matrix shape: {user_movie_matrix.shape}")
        sparsity = (user_movie_matrix.isna().sum().sum() / (user_movie_matrix.shape[0] * user_movie_matrix.shape[1]) * 100)
        print(f"Sparsity: {sparsity:.2f}%")
        return user_movie_matrix
    
    def get_popular_movies(self, min_ratings=100, top_n=20):
        popular = self.movies[self.movies['num_ratings'] >= min_ratings].copy()
        popular = popular.sort_values('avg_rating', ascending=False).head(top_n)
        return popular[['movieId', 'title', 'genres', 'avg_rating', 'num_ratings']]
    
    def save_processed_data(self):
        print("\n" + "="*60)
        print("SAVING DATA")
        print("="*60)
        
        self.movies.to_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_movies.csv', 
                          index=False, encoding='utf-8-sig')
        self.merged_data.to_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_ratings.csv', 
                               index=False, encoding='utf-8-sig')
        
        if self.users is not None:
            self.users.to_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_users.csv',
                            index=False, encoding='utf-8-sig')
        
        print("[SUCCESS] Data saved!")


if __name__ == "__main__":
    print("="*60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("="*60)
    
    preprocessor = DataPreprocessor()
    movies, ratings, users = preprocessor.load_data()
    preprocessor.explore_data()
    preprocessor.preprocess_data()
    preprocessor.get_user_movie_matrix()
    
    print("\n" + "="*60)
    print("TOP MOVIES")
    print("="*60)
    print(preprocessor.get_popular_movies())
    
    preprocessor.save_processed_data()
    
    print("\n" + "="*60)
    print("[SUCCESS] COMPLETE!")
    print("="*60)