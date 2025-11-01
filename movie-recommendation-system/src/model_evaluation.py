# -*- coding: utf-8 -*-
"""
Movie Recommendation System - Model Evaluation & Testing Module
Comprehensive evaluation metrics and testing framework
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time
import os

class ModelEvaluator:
    def __init__(self, cf_system, cbf_system, ratings_df):
        """
        Initialize model evaluator
        
        Args:
            cf_system: Collaborative filtering system
            cbf_system: Content-based filtering system
            ratings_df: Ratings DataFrame
        """
        self.cf_system = cf_system
        self.cbf_system = cbf_system
        self.ratings = ratings_df[['userId', 'movieId', 'rating']].copy()
        self.train_data = None
        self.test_data = None
        self.results = {}
        
    def split_data(self, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        print("\n" + "="*60)
        print("SPLITTING DATA")
        print("="*60)
        
        self.train_data, self.test_data = train_test_split(
            self.ratings,
            test_size=test_size,
            random_state=random_state
        )
        
        print(f"Training set: {len(self.train_data)} ratings")
        print(f"Test set: {len(self.test_data)} ratings")
        
        return self.train_data, self.test_data
    
    def evaluate_svd(self, sample_size=500):
        """Evaluate SVD model"""
        print("\n" + "="*60)
        print("EVALUATING SVD MODEL")
        print("="*60)
        
        predictions = []
        actuals = []
        start_time = time.time()
        
        # Sample test data for faster evaluation
        test_sample = self.test_data.sample(min(sample_size, len(self.test_data)), random_state=42)
        
        evaluated_count = 0
        for idx, row in test_sample.iterrows():
            try:
                user_id = row['userId']
                movie_id = row['movieId']
                
                # Check if user exists in matrix
                if user_id in self.cf_system.user_movie_matrix.index:
                    # Get predicted rating from user vector
                    user_vector = self.cf_system.user_movie_matrix.loc[user_id].fillna(0).values.reshape(1, -1)
                    user_svd = self.cf_system.svd_model.transform(user_vector)
                    
                    # Get movie index
                    if movie_id in self.cf_system.user_movie_matrix.columns:
                        movie_idx = list(self.cf_system.user_movie_matrix.columns).index(movie_id)
                        all_movies_svd = self.cf_system.svd_model.transform(self.cf_system.user_movie_matrix.fillna(0))
                        predicted_ratings = np.dot(user_svd, all_movies_svd.T).flatten()
                        
                        predictions.append(predicted_ratings[movie_idx])
                        actuals.append(row['rating'])
                        evaluated_count += 1
            except Exception as e:
                continue
        
        end_time = time.time()
        
        if len(predictions) > 10:
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(actuals, predictions))
            mae = mean_absolute_error(actuals, predictions)
            
            # Normalize predictions to rating scale
            predictions_clipped = np.clip(predictions, 1, 5)
            rmse_clipped = np.sqrt(mean_squared_error(actuals, predictions_clipped))
            mae_clipped = mean_absolute_error(actuals, predictions_clipped)
            
            # Calculate prediction time
            avg_pred_time = (end_time - start_time) / len(predictions)
            
            self.results['SVD'] = {
                'RMSE': rmse_clipped,
                'MAE': mae_clipped,
                'Avg_Prediction_Time': avg_pred_time,
                'predictions': predictions_clipped,
                'actuals': actuals,
                'sample_size': len(predictions)
            }
            
            print(f"\nEvaluated on {len(predictions)} predictions")
            print(f"RMSE: {rmse_clipped:.4f}")
            print(f"MAE: {mae_clipped:.4f}")
            print(f"Average prediction time: {avg_pred_time*1000:.2f} ms")
            
            return self.results['SVD']
        else:
            print("[WARNING] Not enough predictions for evaluation")
            return None
    
    def calculate_coverage(self, n_users=50):
        """Calculate catalog coverage"""
        print("\nCalculating catalog coverage...")
        
        all_movies = set(self.ratings['movieId'].unique())
        recommended_movies = set()
        
        test_users = self.test_data['userId'].unique()[:n_users]
        
        for user_id in test_users:
            try:
                recs = self.cf_system.svd_recommendations(user_id, n_recommendations=10)
                if recs is not None and len(recs) > 0:
                    recommended_movies.update(recs['movieId'].values)
            except:
                continue
        
        coverage = len(recommended_movies) / len(all_movies) * 100
        print(f"Catalog Coverage: {coverage:.2f}%")
        return coverage
    
    def calculate_diversity(self, n_users=30):
        """Calculate recommendation diversity"""
        print("Calculating diversity...")
        
        all_genres = []
        test_users = self.test_data['userId'].unique()[:n_users]
        
        for user_id in test_users:
            try:
                recs = self.cbf_system.get_genre_based_recommendations(user_id, n_recommendations=10)
                if recs is not None and 'genres' in recs.columns:
                    for genres in recs['genres']:
                        if pd.notna(genres):
                            all_genres.extend(genres.split('|'))
            except:
                continue
        
        if len(all_genres) > 0:
            unique_genres = len(set(all_genres))
            diversity_score = unique_genres / len(all_genres) * 100
            print(f"Genre Diversity: {diversity_score:.2f}%")
            return diversity_score
        return 0
    
    def calculate_precision_at_k(self, k=10, threshold=4.0, n_users=50):
        """Calculate Precision@K"""
        print(f"\nCalculating Precision@{k}...")
        
        precisions = []
        test_users = self.test_data['userId'].unique()[:n_users]
        
        for user_id in test_users:
            try:
                # Get user's actual high-rated movies
                user_test = self.test_data[self.test_data['userId'] == user_id]
                relevant_items = set(user_test[user_test['rating'] >= threshold]['movieId'].values)
                
                if len(relevant_items) == 0:
                    continue
                
                # Get top-k recommendations
                recs = self.cf_system.svd_recommendations(user_id, k)
                if recs is None or len(recs) == 0:
                    continue
                
                recommended_items = set(recs['movieId'].values)
                
                # Calculate precision
                hits = len(relevant_items.intersection(recommended_items))
                precision = hits / k
                precisions.append(precision)
            except:
                continue
        
        if len(precisions) > 0:
            avg_precision = np.mean(precisions)
            print(f"Precision@{k}: {avg_precision:.4f}")
            return avg_precision
        return 0
    
    def calculate_recall_at_k(self, k=10, threshold=4.0, n_users=50):
        """Calculate Recall@K"""
        print(f"Calculating Recall@{k}...")
        
        recalls = []
        test_users = self.test_data['userId'].unique()[:n_users]
        
        for user_id in test_users:
            try:
                # Get user's actual high-rated movies
                user_test = self.test_data[self.test_data['userId'] == user_id]
                relevant_items = set(user_test[user_test['rating'] >= threshold]['movieId'].values)
                
                if len(relevant_items) == 0:
                    continue
                
                # Get top-k recommendations
                recs = self.cf_system.svd_recommendations(user_id, k)
                if recs is None or len(recs) == 0:
                    continue
                
                recommended_items = set(recs['movieId'].values)
                
                # Calculate recall
                hits = len(relevant_items.intersection(recommended_items))
                recall = hits / len(relevant_items)
                recalls.append(recall)
            except:
                continue
        
        if len(recalls) > 0:
            avg_recall = np.mean(recalls)
            print(f"Recall@{k}: {avg_recall:.4f}")
            return avg_recall
        return 0
    
    def evaluate_ranking_metrics(self, k=10, n_users=50):
        """Evaluate precision, recall, and F1-score"""
        print("\n" + "="*60)
        print(f"EVALUATING RANKING METRICS @{k}")
        print("="*60)
        
        precision = self.calculate_precision_at_k(k=k, n_users=n_users)
        recall = self.calculate_recall_at_k(k=k, n_users=n_users)
        
        if precision > 0 and recall > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
            print(f"F1-Score: {f1_score:.4f}")
            
            # Calculate coverage and diversity
            coverage = self.calculate_coverage(n_users=n_users)
            diversity = self.calculate_diversity(n_users=min(30, n_users))
            
            return {
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1_score,
                'Coverage': coverage,
                'Diversity': diversity
            }
        else:
            print("[WARNING] Not enough data for ranking metrics")
            return None
    
    def compare_models(self):
        """Compare all models"""
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        comparison_data = []
        
        for model_name, metrics in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'RMSE': f"{metrics.get('RMSE', 'N/A'):.4f}" if isinstance(metrics.get('RMSE'), float) else 'N/A',
                'MAE': f"{metrics.get('MAE', 'N/A'):.4f}" if isinstance(metrics.get('MAE'), float) else 'N/A',
                'Sample Size': metrics.get('sample_size', 'N/A')
            })
        
        if comparison_data:
            comparison_df = pd.DataFrame(comparison_data)
            print("\n", comparison_df.to_string(index=False))
            return comparison_df
        else:
            print("No results to compare")
            return None
    
    def plot_results(self):
        """Plot evaluation results"""
        if not self.results:
            print("[WARNING] No results to plot!")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 1. RMSE Comparison
        models = list(self.results.keys())
        rmse_values = [self.results[m].get('RMSE', 0) for m in models if self.results[m].get('RMSE')]
        
        if rmse_values:
            axes[0, 0].bar(models[:len(rmse_values)], rmse_values, color='skyblue', edgecolor='black')
            axes[0, 0].set_title('RMSE Comparison', fontsize=14, fontweight='bold')
            axes[0, 0].set_ylabel('RMSE')
            axes[0, 0].grid(alpha=0.3, axis='y')
            for i, v in enumerate(rmse_values):
                axes[0, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=10)
        
        # 2. MAE Comparison
        mae_values = [self.results[m].get('MAE', 0) for m in models if self.results[m].get('MAE')]
        
        if mae_values:
            axes[0, 1].bar(models[:len(mae_values)], mae_values, color='coral', edgecolor='black')
            axes[0, 1].set_title('MAE Comparison', fontsize=14, fontweight='bold')
            axes[0, 1].set_ylabel('MAE')
            axes[0, 1].grid(alpha=0.3, axis='y')
            for i, v in enumerate(mae_values):
                axes[0, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=10)
        
        # 3. Prediction vs Actual (for SVD)
        if 'SVD' in self.results and 'predictions' in self.results['SVD']:
            predictions = self.results['SVD']['predictions'][:500]
            actuals = self.results['SVD']['actuals'][:500]
            
            axes[1, 0].scatter(actuals, predictions, alpha=0.5, color='green', s=20)
            axes[1, 0].plot([1, 5], [1, 5], 'r--', linewidth=2, label='Perfect Prediction')
            axes[1, 0].set_title('Predicted vs Actual Ratings (SVD)', fontsize=14, fontweight='bold')
            axes[1, 0].set_xlabel('Actual Rating')
            axes[1, 0].set_ylabel('Predicted Rating')
            axes[1, 0].legend()
            axes[1, 0].grid(alpha=0.3)
            axes[1, 0].set_xlim(0.5, 5.5)
            axes[1, 0].set_ylim(0.5, 5.5)
        
        # 4. Error Distribution
        if 'SVD' in self.results and 'predictions' in self.results['SVD']:
            errors = np.array(self.results['SVD']['predictions']) - np.array(self.results['SVD']['actuals'])
            axes[1, 1].hist(errors, bins=30, color='purple', edgecolor='black', alpha=0.7)
            axes[1, 1].set_title('Prediction Error Distribution', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Prediction Error')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
            axes[1, 1].legend()
            axes[1, 1].grid(alpha=0.3)
            
            # Add statistics
            mean_error = np.mean(errors)
            std_error = np.std(errors)
            axes[1, 1].text(0.05, 0.95, f'Mean: {mean_error:.3f}\nStd: {std_error:.3f}',
                          transform=axes[1, 1].transAxes, verticalalignment='top',
                          bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        eval_path = r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\model_evaluation_results.png'
        plt.savefig(eval_path, dpi=300, bbox_inches='tight')
        print(f"\n[SUCCESS] Evaluation plots saved as '{eval_path}'")
        plt.close()


if __name__ == "__main__":
    print("="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    from data_preprocessing import DataPreprocessor
    from collaborative_filtering import CollaborativeFiltering
    from content_based_filtering import ContentBasedFiltering
    
    # Load processed data
    print("\nLoading data...")
    movies = pd.read_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_movies.csv')
    ratings = pd.read_csv(r'G:\My Drive\movie-recommendation-system\movie-recommendation-system\Data\processed_ratings.csv')
    
    # Use only base rating columns
    base_ratings = ratings[['userId', 'movieId', 'rating']].copy()
    
    print(f"Loaded {len(movies)} movies and {len(base_ratings)} ratings")
    
    # Initialize systems
    print("\nInitializing recommendation systems...")
    cf_system = CollaborativeFiltering(base_ratings, movies)
    cf_system.train_svd_model()
    
    cbf_system = ContentBasedFiltering(movies, base_ratings)
    cbf_system.prepare_content_features()
    cbf_system.compute_similarity_matrix()
    
    # Initialize evaluator
    evaluator = ModelEvaluator(cf_system, cbf_system, base_ratings)
    
    # Split data
    evaluator.split_data(test_size=0.2)
    
    # Evaluate SVD model
    evaluator.evaluate_svd(sample_size=500)
    
    # Evaluate ranking metrics
    ranking_metrics = evaluator.evaluate_ranking_metrics(k=10, n_users=50)
    
    if ranking_metrics:
        print("\n" + "="*60)
        print("RANKING METRICS SUMMARY")
        print("="*60)
        for metric, value in ranking_metrics.items():
            print(f"{metric}: {value:.4f}" if isinstance(value, float) else f"{metric}: {value}")
    
    # Compare models
    evaluator.compare_models()
    
    # Plot results
    evaluator.plot_results()
    
    print("\n" + "="*60)
    print("[SUCCESS] MODEL EVALUATION COMPLETE!")
    print("="*60)