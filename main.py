import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
import os

from utilities import Utilities
from tokenizer import SimpleTokenizer
from dataset import SpeechesClassificationDataset, LanguageModelingDataset

from transformer import EncoderConfig, TransformerEncoder, TransformerDecoder, DecoderConfig
import argparse


seed = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

""" Hyperparameters to use for training to roughly match 
the numbers mentioned in the assignment description """
batch_size = 16  # Number of independent sequences  we will process in parallel
block_size = 32  # Maximum context length for predictions
learning_rate = 1e-3  # Learning rate for the optimizer
n_embd = 64  # Embedding dimension
n_head = 2  # Number of attention heads
n_layer = 4  # Number of transformer layers


eval_interval = 100  # How often to evaluate train and test perplexity during training
max_iters = 500 # For language modeling, we can process all the batches for the entire dataset, but that takes a while, so we'll limit it to 500 iterations. For batch size of 16 and block size of  32, this is roughly, this is  500 * 16 * 32 = 256000 tokens, SOTA LMs are trained on trillions of tokens, so this is a very small dataset.
eval_iters = 200  # Number of iterations to evaluate perplexity on the test set


## classifier training hyperparameters. It is a simple 1 hidden layer feedforward network, with input 
## size of 64, hidden size of 100 and output size of 3.

n_input = 64  # Input size for the classifier, should match the embedding size of the transformer
n_hidden = 100  # Hidden size for the classifier
n_output = 3  # Output size for the classifier, we have 3 classes
epochs_CLS = 15 # epochs for classifier training

def load_texts(directory):
    """
    This function loads all texts from the specified directory, ignoring any files with "test" in their name. The text is used for "training" the tokenizer. Since our tokenizer is simple, we don't need to do any training, but we still need to ignore the test data. 
    """

    texts = []
    files = os.listdir(directory)
    for filename in files: 
        if "test" in filename:  ## don't "read test files"
            continue
        with open(os.path.join(directory, filename), 'r', encoding='utf-8') as file:
            texts.append(file.read())
    return texts

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["CLS", "LM", "EXP"], help="Run CLS or LM part")
    return parser.parse_args()

# def collate_batch(batch):
#     """ Collate a batch of data into a single tensor with padding."""
#     data, labels = zip(*batch)  # Separate the data and labels
#     # Pad sequences to the fixed length
#     padded_sequences = pad_sequence(data, batch_first=True, padding_value=0)
#     padded_sequences = padded_sequences[:, :block_size]  # Truncate if longer
#     # Add padding if shorter
#     padded_sequences = torch.nn.functional.pad(padded_sequences, (0, max(0, block_size - padded_sequences.shape[1])), "constant", 0)
#     labels = torch.stack(labels)  
#     return padded_sequences, labels
def collate_batch(batch, add_cls: bool = False, cls_id: int = 1):
    """Collate a batch of data into a single tensor with padding."""
    data, labels = zip(*batch)

    padded_sequences = pad_sequence(data, batch_first=True, padding_value=0)

    # EXP mode
    if add_cls:
        cls_tokens = torch.full((padded_sequences.size(0), 1), cls_id, dtype=torch.long)
        padded_sequences = torch.cat([cls_tokens, padded_sequences], dim=1)

    # Truncate / pad 到 block_size
    padded_sequences = padded_sequences[:, :block_size]
    padded_sequences = torch.nn.functional.pad(
        padded_sequences,
        (0, max(0, block_size - padded_sequences.shape[1])),
        "constant",
        0
    )

    labels = torch.stack(labels)
    return padded_sequences, labels

def compute_classifier_accuracy(classifier, data_loader):
    """ Compute the accuracy of the classifier on the data in data_loader."""
    classifier.eval()
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for X, Y in data_loader:
            X, Y = X.to(device), Y.to(device)
            outputs = classifier(X)
            _, predicted = torch.max(outputs.data, 1)
            total_correct += (predicted == Y).sum().item()
            total_samples += Y.size(0)
        accuracy = (100 * total_correct / total_samples)
        classifier.train()
        return accuracy


def compute_perplexity(decoderLMmodel, data_loader, eval_iters=100):
    """ Compute the perplexity of the decoderLMmodel on the data in data_loader.
    Make sure to use the cross entropy loss for the decoderLMmodel.
    """
    decoderLMmodel.eval()
    losses= []
    for X, Y in data_loader:
        X, Y = X.to(device), Y.to(device)
        loss = decoderLMmodel(X, Y) # your model should be computing the cross entropy loss
        losses.append(loss.item())
        if len(losses) >= eval_iters: break


    losses = torch.tensor(losses)
    mean_loss = losses.mean()
    perplexity = torch.exp(mean_loss).item()  # Calculate perplexity as exp(mean loss)

    decoderLMmodel.train()
    return perplexity

def main(mode):
    # CLS Method
    use_cls_token = (mode == "EXP")
    print(f"[EXP] CLS Token pooling: {use_cls_token}")
    
    # Data for Part 1
    print("Loading data and creating tokenizer ...")
    texts = load_texts('speechesdataset')
    tokenizer = SimpleTokenizer(' '.join(texts)) # create a tokenizer from the data
    print("Vocabulary size is", tokenizer.vocab_size)

    train_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/train_CLS.tsv")
    train_CLS_loader = DataLoader(
    train_CLS_dataset,
    batch_size=batch_size,
    collate_fn=lambda b: collate_batch(b, add_cls=(mode=="EXP")),
    shuffle=True
    )

    test_CLS_dataset = SpeechesClassificationDataset(tokenizer, "speechesdataset/test_CLS.tsv")
    test_CLS_loader = DataLoader(
    test_CLS_dataset,
    batch_size=batch_size,
    collate_fn=lambda b: collate_batch(b, add_cls=(mode=="EXP")),
    shuffle=False
    )

    # Data for Part 2
    inputfile = "speechesdataset/train_LM.txt"
    with open(inputfile, 'r', encoding='utf-8') as f:
        lmtrainText = f.read()
    train_LM_dataset = LanguageModelingDataset(tokenizer, lmtrainText,  block_size)
    train_LM_loader = DataLoader(train_LM_dataset, batch_size=batch_size, shuffle=True)

    def load_lm_file(path):
        with open(path, 'r', encoding='utf-8') as f:
            return f.read()
    test_obama_text = load_lm_file("speechesdataset/test_LM_obama.txt")
    test_wbush_text = load_lm_file("speechesdataset/test_LM_wbush.txt")
    test_hbush_text = load_lm_file("speechesdataset/test_LM_hbush.txt")
    test_LM_obama_loader = DataLoader(LanguageModelingDataset(tokenizer, test_obama_text, block_size), batch_size=batch_size, shuffle=False)
    test_LM_hbush_loader = DataLoader(LanguageModelingDataset(tokenizer, test_hbush_text, block_size), batch_size=batch_size, shuffle=False)
    test_LM_wbush_loader = DataLoader(LanguageModelingDataset(tokenizer, test_wbush_text, block_size), batch_size=batch_size, shuffle=False)

    class MLPClassifier(torch.nn.Module):
        def __init__(self, d_in, d_hidden, d_out):
            super().__init__()
            self.fc1 = torch.nn.Linear(d_in, d_hidden)
            self.fc2 = torch.nn.Linear(d_hidden, d_out)
        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))
        
    class SpeechClassifier(torch.nn.Module):
        def __init__(self, encoder, head):
            super().__init__()
            self.encoder = encoder
            self.head = head
        def forward(self, x_ids):
            token_embs, _ = self.encoder(x_ids, return_attn=False)
            if use_cls_token:
                sent_embs = token_embs[:,0,:]
            else:
                sent_embs = token_embs.mean(dim=1)
            return self.head(sent_embs)
    
    if mode in ["CLS", "EXP"]:
        # two modes
        tag = "EXP" if mode == "EXP" else "CLS"
        cfg = EncoderConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=block_size,
        d_model=n_embd,
        n_heads=n_head,
        d_ff=4 * n_embd,
        n_layers=n_layer,
        dropout=0.1,
        pad_id=0,
        )
        encoder = TransformerEncoder(cfg).to(device)
        head = MLPClassifier(n_input, n_hidden, n_output).to(device)
        classifier = SpeechClassifier(encoder, head).to(device)

        optimizer = torch.optim.AdamW(classifier.parameters(), lr=learning_rate)
        loss_fn = torch.nn.CrossEntropyLoss()

        DEBUG_SMALL_RUN = False
        MAX_CLS_BATCHES = 0

        # for the classification  task, you will train for a fixed number of epochs like this:
        enc_params = sum(p.numel() for p in encoder.parameters())
        print("Encoder #params:", enc_params)
        for epoch in range(epochs_CLS):
            total_loss = 0.0
            total_seen = 0

            for step, (xb, yb) in enumerate(train_CLS_loader):
                xb, yb = xb.to(device), yb.to(device)

                yb = yb.long()
                logits = classifier(xb)
                loss = loss_fn(logits, yb)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item() * xb.size(0)
                total_seen += xb.size(0)

                # Debug Run
                if DEBUG_SMALL_RUN and step + 1 >= MAX_CLS_BATCHES:
                    break

            avg_loss = total_loss / max(1, total_seen)
            train_acc = compute_classifier_accuracy(classifier, train_CLS_loader)
            test_acc  = compute_classifier_accuracy(classifier, test_CLS_loader)
            print(f"[{tag}] epoch={epoch+1}/{epochs_CLS} loss={avg_loss:.4f} train_acc={train_acc:.2f}% test_acc={test_acc:.2f}%")
        # Sanity Check 
        encoder.eval()
        util = Utilities(tokenizer, encoder)

        with open("speechesdataset/train_CLS.tsv", "r", encoding="utf-8") as f:
            line = f.readline().strip().split("\t")
            sentence = line[1]

        util.sanity_check(sentence, block_size)

    if mode == "LM":
        # for the language modeling task, you will iterate over the training data for a fixed number of iterations like this:
        dec_cfg = DecoderConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=block_size,
        d_model=n_embd,
        n_heads=n_head,
        d_ff=100,          # requirement according to assignment
        n_layers=n_layer,
        dropout=0.1,
        pad_id=0,
        )
        decoder = TransformerDecoder(dec_cfg).to(device)
        lm_optimizer = torch.optim.AdamW(decoder.parameters(), lr=learning_rate)

        dec_params = sum(p.numel() for p in decoder.parameters())
        print("Decoder #params:", dec_params)

        # ---- LM training: exactly max_iters iterations ----
        lm_iter = iter(train_LM_loader)

        for it in range(1, max_iters + 1):
            try:
                xb, yb = next(lm_iter)
            except StopIteration:
                lm_iter = iter(train_LM_loader)
                xb, yb = next(lm_iter)

            xb, yb = xb.to(device), yb.to(device)

            decoder.train()
            loss = decoder(xb, yb)

            lm_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            lm_optimizer.step()

            # every 100 iterations: report perplexity (and also at the end)
            if it % 100 == 0 or it == max_iters:
                train_ppl = compute_perplexity(decoder, train_LM_loader, eval_iters=eval_iters)
                obama_ppl = compute_perplexity(decoder, test_LM_obama_loader, eval_iters=eval_iters)
                wbush_ppl = compute_perplexity(decoder, test_LM_wbush_loader, eval_iters=eval_iters)
                hbush_ppl = compute_perplexity(decoder, test_LM_hbush_loader, eval_iters=eval_iters)

                print(f"[LM] iter={it}/{max_iters} loss={loss.item():.4f} "
                    f"train_ppl={train_ppl:.2f} obama={obama_ppl:.2f} wbush={wbush_ppl:.2f} hbush={hbush_ppl:.2f}")
                
        util_lm = Utilities(tokenizer, decoder)
        decoder.eval()

        with open("speechesdataset/train_LM.txt", "r", encoding="utf-8") as f:
            sentence = f.readline().strip()
        util_lm.sanity_check(sentence, block_size)

if __name__ == "__main__":
    args = parse_args()
    main(args.mode)
