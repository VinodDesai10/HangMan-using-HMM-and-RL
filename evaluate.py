# --- REPLACE the contents of evaluate.py with this ---

import torch
import numpy as np
import time

# Import all our classes and functions from the main script
# Make sure your hangman.py file has all the new classes!
from hangman import (
    load_corpus,
    train_hmms,
    get_max_word_length,
    state_to_vector, # This will be our new 2-vector function
    HangmanEnvironment,
    HMMOracle, # This will be our "dumb" HMM-only oracle
    DQNAgent,  # This will be our new "hybrid" agent
    QNetwork,  # This will be our new "hybrid" network
    ALPHABET,
    int_to_char
)

# --- Evaluation Parameters ---
NUM_EVAL_GAMES = 2000
MODEL_PATH = "hangman_dqn_agent.pth"

def evaluate_agent(env, oracle, agent, max_len):
    """
    Runs the agent for a specified number of games with no exploration
    and calculates the final score.
    """
    print(f"--- Starting Evaluation for {NUM_EVAL_GAMES} Games ---")
    
    total_wins = 0
    total_wrong_guesses = 0
    total_repeated_guesses = 0
    
    start_time = time.time()
    
    for game in range(1, NUM_EVAL_GAMES + 1):
        if game % 200 == 0:
            print(f"Playing game {game}/{NUM_EVAL_GAMES}...")
            
        state_tuple = env.reset()
        done = False
        
        while not done:
            # Get HMM probabilities
            hmm_probs = oracle.get_probabilities(state_tuple)
            
            # --- CHANGED: Get both state vectors ---
            word_vec, context_vec = state_to_vector(state_tuple, hmm_probs, max_len)
            
            # --- CHOOSE ACTION WITH EPSILON = 0 ---
            action_int = agent.choose_action(word_vec, context_vec, state_tuple[1], epsilon=0.0)
            action_char = int_to_char(action_int)
            
            # Take step
            next_state_tuple, _, done, info = env.step(action_char)
            
            # Update state
            state_tuple = next_state_tuple
            
            # Track penalties
            if info['wrong_guess']:
                total_wrong_guesses += 1
            if info['repeated_guess']:
                total_repeated_guesses += 1
        
        # Game is done, check for win
        if state_tuple[2] > 0: # Check if lives_left > 0
            total_wins += 1
            
    end_time = time.time()
    
    # --- Calculate Final Metrics ---
    print("\n--- Evaluation Complete ---")
    print(f"Time taken: {end_time - start_time:.2f} seconds")
    
    success_rate = total_wins / NUM_EVAL_GAMES
    
    score_from_wins = success_rate * 2000
    penalty_wrong = total_wrong_guesses * 5
    penalty_repeated = total_repeated_guesses * 2
    
    final_score = score_from_wins - penalty_wrong - penalty_repeated
    
    print("\n--- Final Results ---")
    print(f"Total Games Played: {NUM_EVAL_GAMES}")
    print(f"Total Wins:         {total_wins}")
    print(f"Success Rate:       {success_rate * 100:.2f}%")
    print(f"Total Wrong Guesses:  {total_wrong_guesses} (Penalty: -{penalty_wrong})")
    print(f"Total Repeated Guesses: {total_repeated_guesses} (Penalty: -{penalty_repeated})")
    print("---------------------------------")
    print(f"Final Score:        {final_score:.2f}")


if __name__ == "__main__":
    # --- 1. Load Corpus and HMMs ---
    print("Loading corpus...")
    corpus_file = 'corpus.txt'
    word_database = load_corpus(corpus_file)
    
    print("Loading HMMs...")
    hmm_models = train_hmms(word_database, force_retrain=False)
    
    # --- 2. Initialize Environment and Oracle ---
    print("Initializing environment and oracle...")
    env = HangmanEnvironment(word_database)
    
    # --- CHANGED: Oracle no longer needs word_database ---
    oracle = HMMOracle(hmm_models)

    # --- 3. Initialize Agent and Load Model ---
    max_len = get_max_word_length(word_database)
    
    # --- CHANGED: Get both vector sizes ---
    word_vec_size = max_len * 27
    context_vec_size = 26 + 1 + 26
    
    # --- CHANGED: Agent constructor ---
    agent = DQNAgent(word_vec_size, context_vec_size)
    
    try:
        agent.policy_net.load_state_dict(torch.load(MODEL_PATH))
        print(f"Successfully loaded trained model from {MODEL_PATH}")
    except FileNotFoundError:
        print(f"ERROR: Model file not found at {MODEL_PATH}")
        print("Please run the training script (hangman.py) first.")
        exit()
    except RuntimeError as e:
        print(f"ERROR: Model architecture mismatch! {e}")
        print("This is expected if you changed the QNetwork class.")
        print("Please re-run 'hangman.py' to train the new agent model.")
        exit()

    agent.policy_net.eval() 

    # --- 4. Run Evaluation ---
    evaluate_agent(env, oracle, agent, max_len)