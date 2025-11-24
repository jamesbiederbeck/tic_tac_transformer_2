# Token vocabulary for board state representation
EMPTY = 0  # Empty square
X = 1      # X player
O = 2      # O player

# Model configuration
VOCAB_SIZE = 3      # 3 tokens: empty, X, O
BOARD_SIZE = 9      # 9 squares on a 3x3 board

# Legacy tokens for backward compatibility with old training/play scripts
# These are still used by train.py, play_ai.py, benchmark.py, reinforcement_learn.py
# and generate_data.py which use the old autoregressive approach
START = 9
PAD = 10
SEQ_LENGTH = 10
