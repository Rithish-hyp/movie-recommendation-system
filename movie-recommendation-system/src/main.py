# -*- coding: utf-8 -*-
"""
Movie Recommendation System - Main Application
Complete end-to-end recommendation system with evaluation
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from data_preprocessing import DataPreprocessor
from collaborative_filtering import CollaborativeFiltering
from content_based_filtering import ContentBasedFiltering

class MovieRecommendationSystem:
    def __init__(self):
        """Initialize the complete recommendation system"""
        self.preprocessor = None
        self.cf_system = None
        self.cbf_system = None
        self.movies = None
        self.ratings = None
        self.users = None
        
    def setup(self):
        """Setup and preprocess data"""
        print("="*60)
        print("MOVIE RECOMMENDATION SYSTEM - SETUP")
        print("="*60)
        
        # Load preprocessed data
        print("\nLoading preprocessed data...")
        self.movies = pd.read_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_movies.csv')
        self.ratings = pd.read_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_ratings.csv')
        
        try:
            self.users = pd.read_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_users.csv')
            print(f"[SUCCESS] Loaded {len(self.movies)} movies, {len(self.ratings)} ratings, {len(self.users)} users")
        except:
            print(f"[SUCCESS] Loaded {len(self.movies)} movies, {len(self.ratings)} ratings")
        
        # Show loaded columns
        print(f"Movies columns: {list(self.movies.columns)}")
        print(f"Ratings columns: {list(self.ratings.columns)}")
        
        print("\n" + "="*60)
        print("SETUP COMPLETE")
        print("="*60)
        
    def train_collaborative_filtering(self):
        """Train collaborative filtering models"""
        print("\n" + "="*60)
        print("TRAINING COLLABORATIVE FILTERING MODELS")
        print("="*60)
        
        # Get base ratings columns
        ratings_for_cf = self.ratings[['userId', 'movieId', 'rating']].copy()
        
        # Initialize collaborative filtering
        self.cf_system = CollaborativeFiltering(ratings_for_cf, self.movies)
        
        # Train SVD model
        self.cf_system.train_svd_model()
        
        # Save models
        self.cf_system.save_models()
        
        print("\n" + "="*60)
        print("COLLABORATIVE FILTERING TRAINING COMPLETE")
        print("="*60)
        
    def train_content_based_filtering(self):
        """Train content-based filtering models"""
        print("\n" + "="*60)
        print("TRAINING CONTENT-BASED FILTERING MODELS")
        print("="*60)
        
        # Get base ratings columns
        ratings_for_cbf = self.ratings[['userId', 'movieId', 'rating']].copy()
        
        # Initialize content-based filtering
        self.cbf_system = ContentBasedFiltering(self.movies, ratings_for_cbf)
        
        # Prepare features and compute similarity
        self.cbf_system.prepare_content_features()
        self.cbf_system.compute_similarity_matrix()
        
        # Save model
        self.cbf_system.save_model()
        
        print("\n" + "="*60)
        print("CONTENT-BASED FILTERING TRAINING COMPLETE")
        print("="*60)
        
    def get_recommendations(self, user_id, method='svd', movie_title=None, n_recommendations=10):
        """
        Get movie recommendations for a user
        
        Args:
            user_id: Target user ID
            method: 'user-based', 'item-based', 'svd', 'content', 'genre', 'hybrid', or 'all'
            movie_title: Optional movie title for content-based recommendations
            n_recommendations: Number of recommendations
        """
        print(f"\n{'='*60}")
        print(f"RECOMMENDATIONS FOR USER {user_id}")
        print(f"{'='*60}")
        
        results = {}
        
        if method in ['svd', 'all']:
            print("\n--- SVD (MATRIX FACTORIZATION) ---")
            svd_recs = self.cf_system.svd_recommendations(user_id, n_recommendations)
            if svd_recs is not None and len(svd_recs) > 0:
                print(svd_recs.to_string(index=False))
                results['svd'] = svd_recs
            else:
                print("[WARNING] No SVD recommendations available")
        
        if method in ['genre', 'all']:
            print("\n--- GENRE-BASED RECOMMENDATIONS ---")
            genre_recs = self.cbf_system.get_genre_based_recommendations(user_id, n_recommendations)
            if genre_recs is not None and len(genre_recs) > 0:
                print(genre_recs.to_string(index=False))
                results['genre'] = genre_recs
            else:
                print("[WARNING] No genre recommendations available")
        
        if method in ['content'] and movie_title:
            print(f"\n--- CONTENT-BASED RECOMMENDATIONS (Similar to '{movie_title}') ---")
            content_recs = self.cbf_system.get_content_recommendations(movie_title, n_recommendations)
            if content_recs is not None and len(content_recs) > 0:
                print(content_recs.to_string(index=False))
                results['content'] = content_recs
            else:
                print("[WARNING] No content recommendations available")
        
        if method == 'hybrid':
            print("\n--- HYBRID RECOMMENDATIONS ---")
            hybrid_recs = self.cbf_system.hybrid_recommendations(user_id, movie_title, n_recommendations)
            if hybrid_recs is not None and len(hybrid_recs) > 0:
                print(hybrid_recs.to_string(index=False))
                results['hybrid'] = hybrid_recs
            else:
                print("[WARNING] No hybrid recommendations available")
        
        return results
    
    def visualize_data(self):
        """Create visualizations"""
        print("\n" + "="*60)
        print("GENERATING VISUALIZATIONS")
        print("="*60)
        
        # Use base ratings for visualization
        base_ratings = self.ratings[['userId', 'movieId', 'rating']].copy()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Rating distribution
        axes[0, 0].hist(base_ratings['rating'], bins=10, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Distribution of Ratings', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Rating')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].grid(alpha=0.3)
        
        # 2. Top genres
        all_genres = []
        for genres in self.movies['genres'].dropna():
            all_genres.extend(genres.split('|'))
        
        genre_counts = pd.Series(all_genres).value_counts().head(10)
        axes[0, 1].barh(range(len(genre_counts)), genre_counts.values, color='coral')
        axes[0, 1].set_yticks(range(len(genre_counts)))
        axes[0, 1].set_yticklabels(genre_counts.index)
        axes[0, 1].set_title('Top 10 Movie Genres', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Count')
        axes[0, 1].grid(alpha=0.3, axis='x')
        
        # 3. Movies per year
        if 'year' in self.movies.columns:
            year_counts = self.movies['year'].value_counts().sort_index()
            year_counts = year_counts[(year_counts.index >= 1990) & (year_counts.index <= 2010)]
            axes[1, 0].plot(year_counts.index, year_counts.values, marker='o', color='green', linewidth=2)
            axes[1, 0].set_title('Movies Released per Year (1990-2010)', fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel('Year')
            axes[1, 0].set_ylabel('Number of Movies')
            axes[1, 0].grid(alpha=0.3)
        
        # 4. Rating vs Number of Ratings
        if 'num_ratings' in self.movies.columns and 'avg_rating' in self.movies.columns:
            popular_movies = self.movies[self.movies['num_ratings'] >= 100]
            axes[1, 1].scatter(popular_movies['num_ratings'], popular_movies['avg_rating'], 
                              alpha=0.5, color='purple')
            axes[1, 1].set_title('Average Rating vs Number of Ratings', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Number of Ratings')
            axes[1, 1].set_ylabel('Average Rating')
            axes[1, 1].grid(alpha=0.3)
        
        plt.tight_layout()
        viz_path = r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\visualizations.png'
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        print(f"[SUCCESS] Visualizations saved as '{viz_path}'")
        plt.close()
    
    def show_user_profile(self, user_id):
        """Display user's rating profile"""
        base_ratings = self.ratings[['userId', 'movieId', 'rating']].copy()
        user_ratings = base_ratings[base_ratings['userId'] == user_id]
        
        if len(user_ratings) == 0:
            print(f"[WARNING] User {user_id} has no ratings!")
            return
        
        print(f"\n{'='*60}")
        print(f"USER {user_id} PROFILE")
        print(f"{'='*60}")
        
        # Merge with movie info
        movie_cols = ['movieId']
        if 'title' in self.movies.columns:
            movie_cols.append('title')
        if 'genres' in self.movies.columns:
            movie_cols.append('genres')
        
        user_profile = pd.merge(
            user_ratings, 
            self.movies[movie_cols], 
            on='movieId', 
            how='left'
        )
        
        print(f"\nTotal ratings: {len(user_ratings)}")
        print(f"Average rating: {user_ratings['rating'].mean():.2f}")
        print(f"Rating range: {user_ratings['rating'].min():.1f} - {user_ratings['rating'].max():.1f}")
        
        # Show favorite movies
        print("\nTop 10 Favorite Movies (Highest Rated):")
        favorites = user_profile.sort_values('rating', ascending=False).head(10)
        
        # Display available columns
        display_cols = ['movieId', 'rating']
        if 'title' in favorites.columns:
            display_cols.insert(1, 'title')
        if 'genres' in favorites.columns:
            display_cols.append('genres')
        
        print(favorites[display_cols].to_string(index=False))
        
        # Genre preferences
        if 'genres' in user_profile.columns:
            genre_counts = {}
            for genres in user_profile['genres'].dropna():
                for genre in str(genres).split('|'):
                    genre = genre.strip()
                    if genre and genre != 'nan':
                        genre_counts[genre] = genre_counts.get(genre, 0) + 1
            
            if genre_counts:
                top_genres = sorted(genre_counts.items(), key=lambda x: x[1], reverse=True)[:5]
                print("\nTop Genres:")
                for genre, count in top_genres:
                    print(f"  {genre}: {count} movies")
    
    def show_statistics(self):
        """Show overall system statistics"""
        print("\n" + "="*60)
        print("SYSTEM STATISTICS")
        print("="*60)
        
        base_ratings = self.ratings[['userId', 'movieId', 'rating']].copy()
        
        print(f"\nTotal Movies: {len(self.movies)}")
        print(f"Total Ratings: {len(base_ratings)}")
        print(f"Total Users: {base_ratings['userId'].nunique()}")
        print(f"Average Rating: {base_ratings['rating'].mean():.2f}")
        
        sparsity = (1 - len(base_ratings) / (base_ratings['userId'].nunique() * len(self.movies))) * 100
        print(f"Sparsity: {sparsity:.2f}%")
        
        if 'num_ratings' in self.movies.columns:
            print("\nTop 10 Most Rated Movies:")
            top_movies = self.movies.sort_values('num_ratings', ascending=False).head(10)
            display_cols = ['title', 'genres', 'avg_rating', 'num_ratings'] if 'title' in top_movies.columns else ['movieId', 'num_ratings']
            print(top_movies[display_cols].to_string(index=False))


def main():
    """Main execution function"""
    print("="*60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("="*60)
    
    # Initialize system
    rec_system = MovieRecommendationSystem()
    
    # Setup and load data
    rec_system.setup()
    
    # Show statistics
    rec_system.show_statistics()
    
    # Train models
    rec_system.train_collaborative_filtering()
    rec_system.train_content_based_filtering()
    
    # Create visualizations
    rec_system.visualize_data()
    
    # Example recommendations
    test_user_id = 1
    
    # Show user profile
    rec_system.show_user_profile(test_user_id)
    
    # Get recommendations using different methods
    rec_system.get_recommendations(
        user_id=test_user_id,
        method='all',
        movie_title='Toy Story (1995)',
        n_recommendations=10
    )
    
    print("\n" + "="*60)
    print("[SUCCESS] RECOMMENDATION SYSTEM READY!")
    print("="*60)
    print("\nYou can now use the system to get recommendations:")
    print(f"  rec_system.get_recommendations(user_id=1, method='svd', n_recommendations=10)")
    print(f"  rec_system.show_user_profile(user_id=1)")
    print(f"  rec_system.get_recommendations(user_id=1, method='content', movie_title='Toy Story (1995)')")


if __name__ == "__main__":
    main()