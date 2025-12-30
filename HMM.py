import sys
import os
import numpy as np
import matplotlib.pyplot as plt



# FILE HANDLING =======================================

def read_fasta(filename):
    """Read DNA sequence from FASTA file"""
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    headers = [line for line in lines if line.startswith('>')]
    
    if len(headers) == 0:
        raise ValueError("Not a valid FASTA file (no header found)")
    
    if len(headers) > 1:
        raise ValueError(f"Multiple sequences detected ({len(headers)}). Can only handle one at a time")
    
    sequence = ''.join(line.strip() for line in lines if not line.startswith('>'))
    sequence = sequence.upper()
    
    valid_bases = set('ATGC')
    ambiguous_bases = [base for base in sequence if base not in valid_bases]
    ambiguous_count = len(ambiguous_bases)
    
    return sequence, ambiguous_count


def encode_dna(sequence):
    """Convert ATGC to numbers - AT=0, GC=1."""
    mapping = {'A': 0, 'T': 0, 'G': 1, 'C': 1}
    return np.array([mapping[base] for base in sequence if base in mapping])


def calculate_gc_content(sequence, window_size=100):
    """Calculate GC content in sliding windows"""
    encoded = encode_dna(sequence)
    gc_content = []
    
    for i in range(len(encoded) - window_size + 1):
        window = encoded[i:i+window_size]
        gc_content.append(np.mean(window))
    
    # Pad the end to match sequence length
    gc_content.extend([gc_content[-1]] * (window_size - 1))
    
    return np.array(gc_content)

# SYNTHETIC DATA GENERATION =======================================

def generate_at_rich(length):
    """Generate AT-rich sequence (with 70% AT content)"""
    bases = ['A', 'T'] * 7 + ['G', 'C'] * 3
    return ''.join(np.random.choice(bases, length))


def generate_gc_rich(length):
    """Generate GC-rich sequence (anything with 70% GC content)"""
    bases = ['G', 'C'] * 7 + ['A', 'T'] * 3
    return ''.join(np.random.choice(bases, length))


def generate_synthetic_dna(length=10000, n_regions=3):
    """Generate DNA with planted GC-rich regions"""
    sequence = []
    labels = np.zeros(length, dtype=int)
    
    region_size = 1000
    gap_size = 2000
    
    pos = 0
    for i in range(n_regions):
        if pos + gap_size <= length:
            sequence.append(generate_at_rich(gap_size))
            pos += gap_size
        
        if pos + region_size <= length:
            sequence.append(generate_gc_rich(region_size))
            labels[pos:pos+region_size] = 1
            pos += region_size
    
    if pos < length:
        sequence.append(generate_at_rich(length - pos))
    
    return ''.join(sequence)[:length], labels[:length]


# HMM ========================================================

class SimpleHMM:
    """
    2-state HMM for DNA sequences
    State 0 = AT-rich, State 1 = GC-rich
    """
    
    def __init__(self, obs=None):
        """Initialize HMM with better default parameters"""
        
        self.trans = np.array([[0.9995, 0.0005],   
                               [0.0005, 0.9995]])   
        
        
        self.emit = np.array([[0.70, 0.30], 
                              [0.30, 0.70]])  
        
        # Start in AT-rich state since it is more common
        self.initial = np.array([0.8, 0.2])
    
    def forward(self, obs):
        """Forward algorithm"""
        T = len(obs)
        alpha = np.zeros((T, 2))
        scale = np.zeros(T)
        
        alpha[0] = self.initial * self.emit[:, obs[0]]
        scale[0] = alpha[0].sum()
        alpha[0] /= (scale[0] + 1e-10)
        
        for t in range(1, T):
            for j in range(2):
                alpha[t, j] = (alpha[t-1] @ self.trans[:, j]) * self.emit[j, obs[t]]
            scale[t] = alpha[t].sum()
            alpha[t] /= (scale[t] + 1e-10)
        
        log_lik = np.sum(np.log(scale + 1e-10))
        
        return alpha, scale, log_lik
    
    def _backward(self, obs, scale):
        """Backward algorithm"""
        T = len(obs)
        beta = np.zeros((T, 2))
        beta[-1] = 1.0
        
        for t in range(T-2, -1, -1):
            for i in range(2):
                beta[t, i] = (self.trans[i, :] * self.emit[:, obs[t+1]] * beta[t+1]).sum()
            beta[t] /= (scale[t+1] + 1e-10)
        
        return beta
    
    def viterbi(self, obs):
        """Viterbi algorithm to find most likely state sequence"""
        T = len(obs)
        delta = np.zeros((T, 2))
        psi = np.zeros((T, 2), dtype=int)
        
        delta[0] = np.log(self.initial + 1e-10) + np.log(self.emit[:, obs[0]] + 1e-10)
        
        for t in range(1, T):
            for j in range(2):
                probs = delta[t-1] + np.log(self.trans[:, j] + 1e-10)
                psi[t, j] = np.argmax(probs)
                delta[t, j] = probs[psi[t, j]] + np.log(self.emit[j, obs[t]] + 1e-10)
        
        path = np.zeros(T, dtype=int)
        path[-1] = np.argmax(delta[-1])
        for t in range(T-2, -1, -1):
            path[t] = psi[t+1, path[t+1]]
        
        return path
    
    def train(self, obs, max_iter=50):
        """Train HMM using Baum-Welch"""
        likelihoods = []
        
        for iteration in range(max_iter):
            alpha, scale, log_lik = self.forward(obs)
            beta = self._backward(obs, scale)
            likelihoods.append(log_lik)
            
            if iteration > 0 and abs(likelihoods[-1] - likelihoods[-2]) < 1e-6:
                break
            
            T = len(obs)
            
            gamma = np.zeros((T, 2))
            for t in range(T):
                gamma[t] = alpha[t] * beta[t]
                gamma[t] /= (gamma[t].sum() + 1e-10)
            
            xi = np.zeros((T-1, 2, 2))
            for t in range(T-1):
                for i in range(2):
                    for j in range(2):
                        xi[t, i, j] = alpha[t, i] * self.trans[i, j] * \
                                      self.emit[j, obs[t+1]] * beta[t+1, j]
                denom = xi[t].sum()
                if denom > 0:
                    xi[t] /= denom
            
            # Update parameters with constraints
            self.initial = gamma[0]
            
            for i in range(2):
                denom = gamma[:-1, i].sum()
                if denom > 0:
                    for j in range(2):
                        numer = xi[:, i, j].sum()
                        self.trans[i, j] = numer / denom
            
            # Ensure transitions stay reasonable
            for i in range(2):
                self.trans[i] = np.clip(self.trans[i], 0.0001, 0.9999)
                self.trans[i] /= self.trans[i].sum()
            
            for i in range(2):
                denom = gamma[:, i].sum()
                if denom > 0:
                    for k in range(2):
                        numer = 0.0
                        for t in range(T):
                            if obs[t] == k:
                                numer += gamma[t, i]
                        self.emit[i, k] = numer / denom
            
            # Ensure emissions stay reasonable
            for i in range(2):
                self.emit[i] = np.clip(self.emit[i], 0.05, 0.95)
                self.emit[i] /= self.emit[i].sum()
        
        return likelihoods


# INFO + GRAPHS =======================================================

def evaluate(true_labels, predictions):
    """Calculates accuracy"""
    return np.mean(true_labels == predictions)


def detect_gc_regions(predictions, min_region_size=100):
    """Detect GC-rich regions from predictions"""
    regions = []
    in_region = False
    region_start = 0
    
    for i, state in enumerate(predictions):
        if state == 1:
            if not in_region:
                region_start = i
                in_region = True
        else:
            if in_region:
                region_end = i - 1
                region_size = region_end - region_start + 1
                if region_size >= min_region_size:
                    regions.append((region_start, region_end, region_size))
                in_region = False
    
    if in_region:
        region_end = len(predictions) - 1
        region_size = region_end - region_start + 1
        if region_size >= min_region_size:
            regions.append((region_start, region_end, region_size))
    
    return regions


def plot_results(sequence, predictions, min_region_size=100, true_labels=None):
    """Create graphs showing GC content and predictions"""
    
    # Calculate GC content
    window_size = 100
    gc_content = calculate_gc_content(sequence, window_size)
    
    # Match lengths
    min_len = min(len(gc_content), len(predictions))
    gc_content = gc_content[:min_len]
    predictions = predictions[:min_len]
    positions = np.arange(min_len)
    
    # Detect regions
    gc_regions = detect_gc_regions(predictions, min_region_size)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    
    # Top plot for GC content with a threshold line
    ax1.plot(positions, gc_content * 100, color='steelblue', linewidth=0.5, alpha=0.7)
    ax1.axhline(y=60, color='red', linestyle='--', linewidth=1, alpha=0.5, label='60% threshold')
    ax1.fill_between(positions, 0, gc_content * 100, alpha=0.2, color='steelblue')
    ax1.set_ylabel('GC Content (%)', fontsize=11)
    ax1.set_title('GC Content (100 bp windows)', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, 100)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # Bottom plot has HMM predictions with regions highlighted - took extra effort to make it look good!
    ax2.fill_between(positions, 0, predictions, alpha=0.3, color='green', step='post', label='GC-rich regions')
    
    # Highlight detected regions
    for idx, (start, end, size) in enumerate(gc_regions, 1):
        ax2.axvspan(start, end, alpha=0.2, color='yellow')
        mid = (start + end) / 2
        ax2.text(mid, 0.5, f'{idx}\n{size:,}bp', ha='center', va='center', 
                fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax2.set_ylabel('State', fontsize=11)
    ax2.set_xlabel('Position (bp)', fontsize=11)
    ax2.set_title(f'HMM Predictions - {len(gc_regions)} GC-rich region(s) detected (≥{min_region_size} bp)', 
                 fontsize=12, fontweight='bold')
    ax2.set_ylim(-0.1, 1.1)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['AT-rich', 'GC-rich'])
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Format x-axis
    if min_len > 1000:
        ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x):,}'))
    
    plt.tight_layout()
    plt.savefig('hmm_results.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    return gc_regions

# MAIN =======================================================

def main():
    # Check for FASTA file
    if len(sys.argv) > 1:
        fasta_file = sys.argv[1]
        
        if not os.path.exists(fasta_file):
            print(f"Error: File '{fasta_file}' not found")
            sys.exit(1)
        
        try:
            sequence, ambiguous_count = read_fasta(fasta_file)
            true_labels = None
            print(f"Loaded sequence from '{fasta_file}'")
        except ValueError as e:
            print(f"Error: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Error reading FASTA file: {e}")
            sys.exit(1)
    else:
        print("No FASTA file provided, generating synthetic data...")
        sequence, true_labels = generate_synthetic_dna(length=10000, n_regions=3)
        ambiguous_count = 0
    
    # Encode DNA
    observations = encode_dna(sequence)
    
    # Ambiguous base pairs info
    total_bases = len(sequence)
    ambiguous_percentage = (ambiguous_count / total_bases * 100) if total_bases > 0 else 0.0
    print(f"ambiguous base pairs: {ambiguous_count} ({ambiguous_percentage:.2f}%)")
    
    # Trains the HMM
    print(f"Training HMM on sequence (length: {len(sequence):,} bp)...")
    hmm = SimpleHMM(obs=observations)
    likelihoods = hmm.train(observations, max_iter=50)
    print(f"Training complete ({len(likelihoods)} iterations)")
    
    # Predict regions
    predictions = hmm.viterbi(observations)
    
    # Evaluate if ground truth available
    if true_labels is not None:
        accuracy = evaluate(true_labels, predictions)
        print(f"Accuracy: {accuracy:.1%}")
    
    # Creats the graphs
    min_region_size = 100
    plot_results(sequence, predictions, min_region_size, true_labels)
    print("Results saved to 'hmm_results.png'")


if __name__ == "__main__":
    main()