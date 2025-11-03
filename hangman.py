import string
import random
from collections import defaultdict
import numpy as np
from hmmlearn import hmm
import pickle
import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import json

# --- Configuration ---
ALPHABET = list(string.ascii_lowercase)
LIVES = 6

# --- Helper functions for HMM training ---

def char_to_int(char: str) -> int:
    """Converts a character 'a'-'z' to an integer 0-25."""
    return ord(char.lower()) - ord('a')

def int_to_char(val: int) -> str:
    """Converts an integer 0-25 to a character 'a'-'z'."""
    return chr(val + ord('a'))

def words_to_sequences(words: list[str]) -> tuple[np.ndarray, list[int]]:
    """
    Converts a list of words into the format hmmlearn requires:
    - A single concatenated array of observations (X).
    - A list of sequence lengths.
    """
    sequences = []
    lengths = []
    for word in words:
        seq = [char_to_int(char) for char in word]
        sequences.extend(seq)
        lengths.append(len(word))
    
    X = np.array(sequences).reshape(-1, 1)
    return X, lengths

# --- Corpus Loading Function ---

def load_corpus(file_path: str) -> dict[int, list[str]]:
    """
    Loads the corpus.txt file and groups words by their length.
    
    [cite_start][cite: 36] We are provided a single corpus.txt file.
    Words are converted to lowercase and duplicates are removed.
    """
    print(f"Loading corpus from {file_path}...")
    word_dict = defaultdict(list)
    unique_words = set()

    with open(file_path, 'r') as f:
        for word in f:
            cleaned_word = word.strip().lower()
            if cleaned_word and cleaned_word.isalpha():
                if cleaned_word not in unique_words:
                    unique_words.add(cleaned_word)
                    word_dict[len(cleaned_word)].append(cleaned_word)

    print(f"Corpus loaded. Found {len(unique_words)} unique words.")
    print("Example: 5-letter words found:", len(word_dict[5]))
    return word_dict

# --- HMM Training Function ---

# --- HMM Training Function (Corrected) ---

def train_hmms(word_dict: dict[int, list[str]], force_retrain: bool = False) -> dict[int, hmm.CategoricalHMM]:
    """
    Trains and saves/loads an HMM for each word length.
    """
    hmm_models = {}
    save_dir = "hmm_models"
    os.makedirs(save_dir, exist_ok=True)
    
    for length, words in word_dict.items():
        if length < 2: 
            continue
            
        model_file = os.path.join(save_dir, f"hmm_len_{length}.pkl")
        
        if os.path.exists(model_file) and not force_retrain:
            print(f"Loading pre-trained HMM for length {length}...")
            with open(model_file, 'rb') as f:
                hmm_models[length] = pickle.load(f)
            continue

        print(f"Training HMM for length {length} (words: {len(words)})...")
        
        X, lengths = words_to_sequences(words)
        
        # --- CHANGE 1: Use CategoricalHMM ---
        model = hmm.CategoricalHMM(
            n_components=length,      # Hidden states = word length
            # --- CHANGE 2: Add n_features ---
            n_features=len(ALPHABET), # Number of possible emissions ('a'-'z')
            n_iter=100,
            tol=1e-4,
            verbose=False,
            params="e",
            init_params=""
        ) 

        start_prob = np.zeros(length)
        start_prob[0] = 1.0
        model.startprob_ = start_prob

        trans_matrix = np.zeros((length, length))
        for i in range(length - 1):
            trans_matrix[i, i + 1] = 1.0
        trans_matrix[length - 1, length - 1] = 1.0
        model.transmat_ = trans_matrix
        
        model.emissionprob_ = np.full((length, len(ALPHABET)), 1.0 / len(ALPHABET))

        try:
            model.fit(X, lengths)
            hmm_models[length] = model
            
            with open(model_file, 'wb') as f:
                pickle.dump(model, f)
            print(f"  -> Training complete. Model saved to {model_file}")
            
        except ValueError as e:
            print(f"  -> ERROR training HMM for length {length}: {e}")
            print("     This can happen if there's not enough data. Skipping.")

    print("All HMM models trained and loaded.")
    return hmm_models


# --- HMM Oracle Class ---

# --- REPLACE your HMMOracle class with this ---
class HMMOracle:
    """
    The HMM "Oracle". Uses *only* the pre-trained HMMs to provide
    the "intuition" based on positional letter frequency.
    """
    def __init__(self, hmm_models: dict[int, hmm.CategoricalHMM]):
        self.models = hmm_models

    def get_probabilities(self, state: tuple[str, frozenset[str], int]) -> np.ndarray:
        """
        Given the current state, estimate the probability of each
        remaining letter appearing in any of the blank spots.
        """
        masked_word, guessed_letters, _ = state
        word_len = len(masked_word)
        
        # Get the HMM for this word length
        model = self.models.get(word_len)
        
        # Initialize a probability vector for the alphabet
        prob_vector = np.zeros(len(ALPHABET))
        
        if model is None:
            # Fallback for lengths we couldn't train
            prob_vector.fill(1.0)
        else:
            # Get the emission probabilities from the trained HMM
            emission_probs = model.emissionprob_
            
            # Sum the probabilities for all *blank* positions
            for i, char in enumerate(masked_word):
                if char == '_':
                    # emission_probs[i] is the 26-element prob vector for position i
                    prob_vector += emission_probs[i]

        # Zero out probabilities for letters already guessed
        for letter in guessed_letters:
            prob_vector[char_to_int(letter)] = 0.0
            
        # Normalize the vector so it sums to 1
        total_prob = np.sum(prob_vector)
        if total_prob > 0:
            prob_vector /= total_prob
        else:
            # Fallback: uniform prob for all remaining unguessed letters
            prob_vector.fill(1.0)
            for letter in guessed_letters:
                prob_vector[char_to_int(letter)] = 0.0
            total = np.sum(prob_vector)
            if total > 0:
                prob_vector /= total
                
        return prob_vector
# --- Hangman Environment Class ---

class HangmanEnvironment:
    """
    [cite_start]A class to represent the Hangman game environment[cite: 27].
    The agent will interact with this environment. 
    """
    def __init__(self, word_dict: dict[int, list[str]]):
        self.word_dict = word_dict
        self.possible_word_lengths = sorted(word_dict.keys())
        self.reset()

    def reset(self) -> tuple[str, frozenset[str], int]:
        """
        Starts a new game of Hangman.
        - [cite_start]Picks a random word from the corpus[cite: 38].
        - Resets lives, guessed letters, and the masked word.
        - Returns the initial state.
        """
        word_length = random.choice(self.possible_word_lengths)
        self.secret_word = random.choice(self.word_dict[word_length])
        
        self.lives_left = LIVES
        self.guessed_letters = set()
        self.masked_word = "_" * len(self.secret_word)
        
        return self.get_state()

    def get_state(self) -> tuple[str, frozenset[str], int]:
        """
        Returns the current state of the game.
        [cite_start][cite: 30] State includes the masked word, guessed letters, and lives.
        We use a frozenset for guessed_letters to make the state hashable.
        """
        return (self.masked_word, frozenset(self.guessed_letters), self.lives_left)

    # --- REPLACE your old step method in HangmanEnvironment with this ---
    def step(self, action: str) -> tuple[tuple[str, frozenset[str], int], float, bool, dict]:
        """
        Processes a single 'action' (a guessed letter) and returns the
        state, reward, done flag, and info.
        """
        action = action.lower()
        info = {'repeated_guess': False, 'wrong_guess': False}
        done = False

        # --- 1. Check for invalid or repeated guess ---
        if action not in ALPHABET or action in self.guessed_letters:
            info['repeated_guess'] = True
            reward = -2.0  # Penalty for repeated guess 
            return self.get_state(), reward, done, info
        
        self.guessed_letters.add(action)

        # --- 2. Check if guess is in the secret word ---
        if action in self.secret_word:
            # Correct guess
            new_masked_word = list(self.masked_word)
            for i, char in enumerate(self.secret_word):
                if char == action:
                    new_masked_word[i] = action
            self.masked_word = "".join(new_masked_word)
            
            # Check for win
            if self.masked_word == self.secret_word:
                done = True
                reward = 50.0  # Large reward for winning
            else:
                reward = 5.0    # Small reward for a correct guess
        else:
            # Wrong guess
            self.lives_left -= 1
            info['wrong_guess'] = True
            reward = -5.0  # Penalty for wrong guess 

        # --- 3. Check for game over (loss) ---
        if self.lives_left <= 0:
            done = True
            # If we already won, don't overwrite the win reward
            if not self.masked_word == self.secret_word: 
                reward = -50.0 # Large penalty for losing

        return self.get_state(), reward, done, info
    
# --- Random Agent Class ---

class RandomAgent:
    """A simple agent that guesses random, un-guessed letters."""
    def choose_action(self, state: tuple[str, frozenset[str], int]) -> str:
        """
        [cite_start][cite: 31] Actions are letters from the alphabet not yet guessed.
        """
        _, guessed_letters, _ = state
        
        possible_actions = [letter for letter in ALPHABET if letter not in guessed_letters]
        
        if not possible_actions:
            return random.choice(ALPHABET)
            
        return random.choice(possible_actions)

# --- Main execution: Load data, train HMMs, and test oracle ---

# --- Add this function after your HMM helper functions ---
def get_max_word_length(word_dict: dict[int, list[str]]) -> int:
    """Finds the maximum word length in the corpus."""
    return max(word_dict.keys())

# --- REPLACE your old state_to_vector function ---
# --- REPLACE your state_to_vector function with this ---
def state_to_vector(state: tuple[str, frozenset[str], int], 
                    hmm_probs: np.ndarray, 
                    max_len: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Converts the state into two feature vectors for the hybrid network:
    1. word_vector: One-hot encoding of the masked word.
    2. context_vector: Guessed letters, lives, and HMM probabilities.
    """
    masked_word, guessed_letters, lives_left = state

    # --- Vector 1: Word Features (One-hot) ---
    word_vector = np.zeros(max_len * 27)
    for i, char in enumerate(masked_word):
        if char == '_':
            word_vector[i * 27 + 26] = 1.0 # 'blank' feature
        else:
            word_vector[i * 27 + char_to_int(char)] = 1.0

    # --- Vector 2: Context Features (Dense) ---
    guessed_features = np.zeros(len(ALPHABET))
    for letter in guessed_letters:
        guessed_features[char_to_int(letter)] = 1.0
        
    lives_feature = np.array([lives_left / LIVES])
    
    context_vector = np.concatenate([
        guessed_features,
        lives_feature,
        hmm_probs
    ])
    
    return word_vector, context_vector


# --- Define the Q-Network (the "Brain") ---
# --- REPLACE your QNetwork class with this ---
class QNetwork(nn.Module):
    """
    A hybrid Q-Network that processes the sparse word vector and
    the dense context vector separately.
    """
    def __init__(self, word_vec_size: int, context_vec_size: int, output_size: int):
        super(QNetwork, self).__init__()
        
        # Head 1: Processes the large/sparse word vector
        self.word_layer1 = nn.Linear(word_vec_size, 256)
        self.word_layer2 = nn.Linear(256, 128)
        
        # Head 2: Processes the small/dense context vector
        self.context_layer1 = nn.Linear(context_vec_size, 128)
        
        # Combiner: Combines the processed vectors
        self.combiner_layer1 = nn.Linear(128 + 128, 256) # 128 from each head
        self.combiner_layer2 = nn.Linear(256, output_size)

    def forward(self, word_vec: torch.Tensor, context_vec: torch.Tensor) -> torch.Tensor:
        # Process head 1
        w = F.relu(self.word_layer1(word_vec))
        w = F.relu(self.word_layer2(w))
        
        # Process head 2
        c = F.relu(self.context_layer1(context_vec))
        
        # Combine
        combined = torch.cat((w, c), dim=1)
        
        # Final Q-value calculation
        x = F.relu(self.combiner_layer1(combined))
        return self.combiner_layer2(x)
    
    
# --- Define the Replay Memory ---
class ReplayMemory:
    """Stores experiences (state, action, reward, next_state, done) for training."""
    def __init__(self, capacity: int):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save an experience."""
        self.memory.append(args)

    def sample(self, batch_size: int) -> list:
        """Sample a random batch of experiences."""
        return random.sample(self.memory, batch_size)

    def __len__(self) -> int:
        return len(self.memory)

# --- Define the DQNAgent ---
# --- REPLACE your DQNAgent class with this ---
class DQNAgent:
    """The RL Agent that learns to play Hangman (Hybrid Network Version)."""
    def __init__(self, word_vec_size: int, context_vec_size: int):
        self.action_size = len(ALPHABET) # 26 actions ('a'-'z')
        
        # Hyperparameters
        self.batch_size = 64
        self.gamma = 0.99
        self.memory = ReplayMemory(10000)
        
        # Main model (policy) and target model
        self.policy_net = QNetwork(word_vec_size, context_vec_size, self.action_size)
        self.target_net = QNetwork(word_vec_size, context_vec_size, self.action_size)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=1e-4)

    def choose_action(self, word_vec: np.ndarray, context_vec: np.ndarray, 
                        guessed_letters: frozenset[str], 
                        epsilon: float) -> int:
        """ Chooses an action using an epsilon-greedy policy. """
        if random.random() < epsilon:
            # Explore
            possible_actions = [i for i in range(self.action_size) 
                                if int_to_char(i) not in guessed_letters]
            if not possible_actions:
                return random.randrange(self.action_size)
            return random.choice(possible_actions)
        else:
            # Exploit
            with torch.no_grad():
                word_tensor = torch.FloatTensor(word_vec).unsqueeze(0)
                context_tensor = torch.FloatTensor(context_vec).unsqueeze(0)
                
                q_values = self.policy_net(word_tensor, context_tensor)[0]
                
                for i in range(self.action_size):
                    if int_to_char(i) in guessed_letters:
                        q_values[i] = -float('inf')
                
                return torch.argmax(q_values).item()

    def learn(self):
        """ Train the policy network using a batch of experiences. """
        if len(self.memory) < self.batch_size:
            return

        experiences = self.memory.sample(self.batch_size)
        
        # Unzip experiences
        states, actions, rewards, next_states, dones = zip(*experiences)
        
        # Separate the state tuples (word_vec, context_vec)
        word_vecs, context_vecs = zip(*states)
        next_word_vecs, next_context_vecs = zip(*next_states)

        # Convert to Tensors
        word_batch = torch.FloatTensor(np.array(word_vecs))
        context_batch = torch.FloatTensor(np.array(context_vecs))
        action_batch = torch.LongTensor(actions).unsqueeze(1)
        reward_batch = torch.FloatTensor(rewards)
        next_word_batch = torch.FloatTensor(np.array(next_word_vecs))
        next_context_batch = torch.FloatTensor(np.array(next_context_vecs))
        done_batch = torch.BoolTensor(dones)

        # 1. Get Q(s, a) for the actions we *actually took*
        q_values = self.policy_net(word_batch, context_batch).gather(1, action_batch)

        # 2. Get max Q(s', a') for the next states
        with torch.no_grad():
            next_q_values = self.target_net(next_word_batch, next_context_batch).max(1)[0]
            next_q_values[done_batch] = 0.0

        # 3. Compute the expected Q-values
        expected_q_values = reward_batch + (self.gamma * next_q_values)

        # 4. Compute loss
        loss = F.mse_loss(q_values, expected_q_values.unsqueeze(1))

        # 5. Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target_net(self):
        """Update the target network to match the policy network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        
# --- Main execution: FULL TRAINING LOOP ---
# --- REPLACE your if __name__ == "__main__": block with this ---
if __name__ == "__main__":
    # --- 1. Setup ---
    print("Loading corpus...")
    corpus_file = 'corpus.txt'
    word_database = load_corpus(corpus_file)
    
    print("Training/Loading HMMs...")
    hmm_models = train_hmms(word_database, force_retrain=False)
    
    print("Initializing environment and agent...")
    env = HangmanEnvironment(word_database)
    
    # --- CHANGED: Oracle no longer needs word_database ---
    oracle = HMMOracle(hmm_models) 
    
    max_len = get_max_word_length(word_database)
    
    # Define our two state vector sizes
    word_vec_size = max_len * 27
    context_vec_size = 26 + 1 + 26 # guessed + lives + hmm
    
    # --- CHANGED: Agent constructor ---
    agent = DQNAgent(word_vec_size, context_vec_size)
    
    print(f"Setup complete. Max word length: {max_len}.")
    print(f"State vector sizes: Word={word_vec_size}, Context={context_vec_size}")

    # --- 2. Training Hyperparameters ---
    num_episodes = 10000 
    epsilon_start = 1.0
    epsilon_end = 0.01
    epsilon_decay = 0.999 # Use the slow decay
    epsilon = epsilon_start
    
    target_update_freq = 10  
    
    episode_rewards = []
    
    best_avg_reward = -float('inf')  
    model_save_path = "hangman_dqn_agent.pth"
    
    # --- 3. The Training Loop ---
    print(f"Starting training for {num_episodes} episodes...")
    for episode in range(1, num_episodes + 1):
        state_tuple = env.reset()
        hmm_probs = oracle.get_probabilities(state_tuple)
        
        # --- CHANGED: state_vec is now two vectors ---
        word_vec, context_vec = state_to_vector(state_tuple, hmm_probs, max_len)
        state_for_memory = (word_vec, context_vec)
        
        done = False
        total_reward = 0
        
        while not done:
            # --- CHANGED: choose_action takes two vectors ---
            action_int = agent.choose_action(word_vec, context_vec, state_tuple[1], epsilon)
            action_char = int_to_char(action_int)
            
            next_state_tuple, reward, done, info = env.step(action_char)
            
            # --- CHANGED: Get next state vectors ---
            next_hmm_probs = oracle.get_probabilities(next_state_tuple)
            next_word_vec, next_context_vec = state_to_vector(next_state_tuple, next_hmm_probs, max_len)
            next_state_for_memory = (next_word_vec, next_context_vec)
            
            # --- CHANGED: Push new state tuple to memory ---
            agent.memory.push(state_for_memory, action_int, reward, next_state_for_memory, done)
            
            # Move to the next state
            state_tuple = next_state_tuple
            word_vec = next_word_vec
            context_vec = next_context_vec
            state_for_memory = next_state_for_memory
            
            total_reward += reward
            agent.learn()

        # --- End of Episode ---
        episode_rewards.append(total_reward)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        
        if episode % target_update_freq == 0:
            agent.update_target_net()
            
        if episode % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            print(f"Episode {episode}/{num_episodes} | Avg Reward (last 100): {avg_reward:.2f} | Epsilon: {epsilon:.4f}")
            
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                torch.save(agent.policy_net.state_dict(), model_save_path)
                print(f"  -> New best model saved with avg reward: {avg_reward:.2f}")

    # --- 4. Final Save ---
    print("Training finished.")
    print(f"Best model saved to {model_save_path} with avg reward: {best_avg_reward:.2f}")

    rewards_save_path = "episode_rewards.json"
    with open(rewards_save_path, 'w') as f:
        json.dump(episode_rewards, f)
    print(f"Episode rewards saved to {rewards_save_path}")