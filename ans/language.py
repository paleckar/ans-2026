from typing import Any, Protocol, Self

import torch

import ans

END_OF_TEXT = "\n"


class LanguageBackbone(Protocol):
    def __call__(self, x: torch.Tensor, state: Any = None) -> tuple[ans.autograd.Variable, Any]:
        """
        Args:
            x: batch of sequences of token indices (integers); shape (N, T)
            state: recurrent state from the previous call (e.g. hidden state h, or a pair (h, c) for LSTM); if None,
                   then the state is initialized to zeros
        Returns:
            logits: next-token scores for every position of every sequence; shape (N, T, V)
            state: recurrent state after the last time step
        """
        ...

    def device(self) -> torch.device: ...


def load_text(path: str = "../data/headlines.txt", val_every: int = 20) -> tuple[str, str]:
    """
    Loads the text file and splits its lines into a training and a validation text. Every `val_every`-th line goes to
    the validation text. Each line in both texts is terminated by the END_OF_TEXT character. The texts also start with
    END_OF_TEXT so that the first line can be generated from scratch as well.

    Args:
        path: path to the text file with one sample per line
        val_every: every `val_every`-th line will be used for validation
    Returns:
        train_text: training text
        val_text: validation text
    """
    with open(path, encoding="utf-8") as f:
        lines = [line.strip() for line in f]
    lines = [line for line in lines if line]
    train_lines = [line for i, line in enumerate(lines) if i % val_every != 0]
    val_lines = [line for i, line in enumerate(lines) if i % val_every == 0]
    train_text = END_OF_TEXT + "".join(line + END_OF_TEXT for line in train_lines)
    val_text = END_OF_TEXT + "".join(line + END_OF_TEXT for line in val_lines)
    return train_text, val_text


class Tokenizer:
    def __init__(self, text: str) -> None:
        """
        Character-level tokenizer. Each token is a single character, the vocabulary consists of all the characters
        present in `text` sorted alphabetically.

        Args:
            text: text to build the vocabulary from
        """
        self.chars = sorted(set(text))
        self.char_to_index = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> torch.Tensor:
        """
        Args:
            text: string of length T
        Returns:
            indices: tensor of character indices into self.chars; shape (T,); dtype torch.long
        """
        ########################################
        # TODO: implement

        raise NotImplementedError

        # ENDTODO
        ########################################

    def decode(self, indices: torch.Tensor | list[int]) -> str:
        """
        Args:
            indices: sequence of character indices; shape (T,)
        Returns:
            text: string of length T
        """
        ########################################
        # TODO: implement

        raise NotImplementedError

        # ENDTODO
        ########################################


def make_sequences(indices: torch.Tensor, seq_len: int) -> torch.utils.data.TensorDataset:
    """
    Cuts a long sequence of token indices into non-overlapping training sequences of length `seq_len`. The target of
    each input token is the token following it, i.e. the targets are the inputs shifted by one position to the left.
    Incomplete sequence at the end is discarded.

    Example:
        >>> ds = make_sequences(torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]), 3)
        >>> ds.tensors
        (tensor([[0, 1, 2],
                 [3, 4, 5]]),
         tensor([[1, 2, 3],
                 [4, 5, 6]]))

    Args:
        indices: long sequence of token indices; shape (L,)
        seq_len: length T of the sequences
    Returns:
        dataset: TensorDataset of pairs (inputs, targets), both of shape (M, T), where M = (L - 1) // T
    """
    ########################################
    # TODO: implement

    raise NotImplementedError

    # ENDTODO
    ########################################

    return torch.utils.data.TensorDataset(inputs, targets)


class LanguageModel(ans.nn.Module):
    def __init__(
        self, backbone: LanguageBackbone, optimizer: ans.nn.Optimizer, max_grad_norm: float | None = None
    ) -> None:
        """
        Args:
            backbone: model mapping input token indices (N, T) to logits (N, T, V), see LanguageBackbone
            optimizer: optimizer of the backbone parameters
            max_grad_norm: if not None, gradients are clipped to this maximum total norm before the optimizer step
        """
        super().__init__()
        self.backbone = backbone
        self.optimizer = optimizer
        self.max_grad_norm = max_grad_norm

    def train_step(self, inputs: torch.Tensor, targets: torch.Tensor) -> tuple[float, torch.Tensor]:
        """
        Performs one step of training: forward pass, loss computation, backward pass, gradient clipping (bonus; if
        self.max_grad_norm is not None), parameters update.

        Args:
            inputs: batch of input sequences of token indices; shape (N, T)
            targets: batch of target sequences of token indices; shape (N, T)
        Returns:
            loss: average cross entropy loss over all N * T tokens of the batch; float
            logits: predicted next-token scores; shape (N, T, V)
        """
        ########################################
        # TODO: implement

        raise NotImplementedError

        # ENDTODO
        ########################################

        return loss.data.item(), logits.data

    def val_step(self, inputs: torch.Tensor, targets: torch.Tensor) -> tuple[float, torch.Tensor]:
        """
        Args:
            inputs: batch of input sequences of token indices; shape (N, T)
            targets: batch of target sequences of token indices; shape (N, T)
        Returns:
            loss: average cross entropy loss over all N * T tokens of the batch; float
            logits: predicted next-token scores; shape (N, T, V)
        """
        ########################################
        # TODO: implement

        raise NotImplementedError

        # ENDTODO
        ########################################

        return loss.data.item(), logits.data

    def save(self, filename: str) -> None:
        torch.save(self, filename)  # not the correct & safe way to do this

    @classmethod
    def load(cls, filename: str) -> Self:
        return torch.load(filename, weights_only=False)  # not the correct & safe way to do this


def train_epoch(model: LanguageModel, loader: ans.data.BatchLoader) -> float:
    """
    Returns:
        mean_loss: average training loss per token
    """
    model.train()
    total_loss, total_tokens = 0.0, 0
    for inputs, targets in loader:
        loss, _ = model.train_step(inputs, targets)
        total_loss += loss * targets.numel()
        total_tokens += targets.numel()
    return total_loss / total_tokens


def validate(model: LanguageModel, loader: ans.data.BatchLoader) -> float:
    """
    Returns:
        mean_loss: average validation loss per token
    """
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for inputs, targets in loader:
        loss, _ = model.val_step(inputs, targets)
        total_loss += loss * targets.numel()
        total_tokens += targets.numel()
    return total_loss / total_tokens


def generate(
    backbone: LanguageBackbone,
    tokenizer: Tokenizer,
    prefix: str = "",
    max_length: int = 200,
    temperature: float = 1.0,
) -> str:
    """
    Generates text character by character by sampling from the next-character distribution predicted by `backbone`.
    The generation is conditioned on END_OF_TEXT followed by `prefix`, i.e. the model "thinks" it is starting a new
    line beginning with `prefix`. The generation stops when the END_OF_TEXT character is sampled (it is not included
    in the output) or when the output reaches `max_length` characters.

    Args:
        backbone: language model backbone, see LanguageBackbone
        tokenizer: tokenizer used to encode and decode the text
        prefix: beginning of the text to be completed by the model
        max_length: maximum length of the output text (including the prefix)
        temperature: next character is sampled from softmax(logits / temperature); if 0, the most probable
                     character (argmax) is chosen
    Returns:
        text: `prefix` followed by the generated characters
    """
    ########################################
    # TODO: implement

    raise NotImplementedError

    # ENDTODO
    ########################################
