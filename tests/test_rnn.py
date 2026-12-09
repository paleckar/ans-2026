import os
import re
from typing import Any

import gdown
import torch

import ans
from tests import ANSTestCase, rand_var

from .test_neural_library import ANSvsTorchFunctions, ANSvsTorchModules
from .test_perceptron_autograd import TestUnaryOp, UnaryOperandType

DATA_PATH = "../data/headlines.txt"
MODEL_PATH = "../output/char_rnn.pt"


class TestTanhVariable(TestUnaryOp):
    @staticmethod
    def forward(x: UnaryOperandType, **kwargs: Any) -> UnaryOperandType:
        return x.tanh()


class TestEmbeddingFunction(ANSvsTorchFunctions):
    configs = [
        ((7,), (5, 3), dict()),
        ((4, 9), (6, 8), dict()),
        ((2, 3, 50), (4, 2), dict()),  # many repeated indices
    ]

    def test_implementation(self):
        self.assertNotCalling(ans.nn.EmbeddingFunction.forward, ["embedding"])
        self.assertNoLoops(ans.nn.EmbeddingFunction.forward)
        self.assertNoLoops(ans.nn.EmbeddingFunction.backward)

    def create_equivalent_functions(self, shape, *args, **kwargs):
        ids = torch.randint(args[0], shape)
        func_ans = lambda w: ans.nn.EmbeddingFunction.apply(ids, w)
        func_pt = lambda w: torch.nn.functional.embedding(ids, w)
        return func_ans, func_pt

    def random_inputs(self, shape, *args, **kwargs):
        return (rand_var(*args, name="weight", requires_grad=True, dtype=torch.float32),)


class TestEmbeddingModule(ANSvsTorchModules):
    configs = [
        ((4, 9), (6, 8), dict()),
        ((2, 3, 50), (4, 2), dict()),
    ]
    trainings = [True]

    def create_equivalent_modules(self, shape, *args, **kwargs):
        self.num_embeddings = args[0]
        return ans.nn.Embedding(*args), torch.nn.Embedding(*args)

    def random_input(self, *shape):
        return torch.randint(self.num_embeddings, shape)

    def check_init(self, module_ans, module_pt):
        self.assertIsInstance(module_ans.weight, ans.autograd.Variable)
        self.assertTupleEqual(module_ans.weight.data.shape, module_pt.weight.shape)
        w = ans.nn.Embedding(1000, 10).weight.data.view(-1)
        self.assertTensorsClose(w.mean(), torch.tensor(0.0), atol=0.05, rtol=0.0, msg="weight should be from N(0, 1)")
        self.assertTensorsClose(w.std(), torch.tensor(1.0), atol=0.05, rtol=0.0, msg="weight should be from N(0, 1)")

    def check_forward_pass(self, module_ans, module_pt, x):
        z_var = module_ans(x)
        z = module_pt(x)
        self.assertIsInstance(z_var, ans.autograd.Variable)
        self.check_output(z_var.data, z)
        return z_var, z

    def check_grads(self, module_ans, module_pt, x):
        self.assertTensorsClose(module_ans.weight.grad, module_pt.weight.grad)


class TestStackFunction(ANSvsTorchFunctions):
    configs = [
        ((3,), (1,), dict(dim=0)),
        ((4, 5), (3,), dict(dim=0)),
        ((4, 5), (3,), dict(dim=1)),
        ((4, 5), (6,), dict(dim=2)),
        ((2, 4, 5), (7,), dict(dim=1)),
    ]

    def test_implementation(self):
        self.assertNoLoops(ans.nn.StackFunction.backward)

    def create_equivalent_functions(self, shape, *args, **kwargs):
        func_ans = lambda *xs: ans.nn.StackFunction.apply(*xs, **kwargs)
        func_pt = lambda *xs: torch.stack(xs, **kwargs)
        return func_ans, func_pt

    def random_inputs(self, shape, *args, **kwargs):
        (num,) = args
        return tuple(rand_var(*shape, name=f"x{i}", requires_grad=True, dtype=torch.float32) for i in range(num))


class RecurrentModulesTest(ANSTestCase):
    """
    Compares ans recurrent modules with their PyTorch counterparts. The ans parameters are named the same as in
    PyTorch (only the `_l0` suffix of torch.nn.RNN/LSTM is missing), but the weight matrices are transposed (as in
    ans.nn.Linear), i.e. weight_ih has shape (input_size, hidden_size) for RNN, or (input_size, 4 * hidden_size) for
    LSTM.
    """

    configs = []  # (num_samples, seq_len, input_size, hidden_size)
    num_gates = 1
    is_lstm = False

    def create_equivalent_modules(self, input_size, hidden_size):
        raise NotImplementedError

    def forward_pt(self, module_pt, x, state):
        raise NotImplementedError

    def forward_ans(self, module_ans, x, state):
        raise NotImplementedError

    @staticmethod
    def sorted_params(module):
        return sorted(module.named_parameters(), key=lambda np: np[0].split(".")[-1])

    def check_init(self, module_ans, input_size, hidden_size):
        params = dict((n.split(".")[-1], p) for n, p in module_ans.named_parameters())
        self.assertSetEqual(set(params), {"weight_ih", "weight_hh", "bias_ih", "bias_hh"})
        g = self.num_gates
        expected_shapes = dict(
            weight_ih=(input_size, g * hidden_size),
            weight_hh=(hidden_size, g * hidden_size),
            bias_ih=(g * hidden_size,),
            bias_hh=(g * hidden_size,),
        )
        k = hidden_size**-0.5
        for name, shape in expected_shapes.items():
            self.assertIsInstance(params[name], ans.autograd.Variable)
            self.assertTupleEqual(tuple(params[name].data.shape), shape, msg=f"Wrong shape of {name}")
            self.assertLessEqual(params[name].data.abs().max().item(), k, msg=f"{name} should be from U(-k, k)")
        # check the distribution on a large module so that the statistics are reliable
        big_hidden_size = 200
        big_module, _ = self.create_equivalent_modules(50, big_hidden_size)
        k_big = big_hidden_size**-0.5
        for name, par in big_module.named_parameters():
            if par.data.ndim < 2:  # biases are too small for reliable statistics
                continue
            self.assertTensorsClose(
                par.data.std(), torch.tensor(k_big / 3**0.5), rtol=0.1, atol=0.0, msg=f"{name} should be from U(-k, k)"
            )

    def clone_params(self, module_ans, module_pt):
        params_ans = self.sorted_params(module_ans)
        params_pt = sorted(module_pt.named_parameters())
        self.assertEqual(len(params_ans), len(params_pt))
        for (_, apar), (_, tpar) in zip(params_ans, params_pt):
            tpar.data = apar.data.clone().t()

    def check_grads(self, module_ans, module_pt):
        for (an, apar), (tn, tpar) in zip(self.sorted_params(module_ans), sorted(module_pt.named_parameters())):
            self.assertIsNotNone(apar.grad, msg=f"Missing gradient of {an}")
            self.assertTensorsClose(apar.grad, tpar.grad.t(), msg=f"d{an}")

    def random_state(self, n, hidden_size):
        if self.is_lstm:
            return (
                rand_var(n, hidden_size, name="h", requires_grad=True, dtype=torch.float32),
                rand_var(n, hidden_size, name="c", requires_grad=True, dtype=torch.float32),
            )
        return rand_var(n, hidden_size, name="h", requires_grad=True, dtype=torch.float32)

    @staticmethod
    def flatten_state(state):
        return list(state) if isinstance(state, tuple) else [state]

    def test_module(self):
        for n, t, input_size, hidden_size in self.configs:
            for with_state in [False, True]:
                msg = (
                    f"\n*** TEST PARAMS CONFIGURATION THAT FAILED ***\n"
                    f"num_samples={n}, seq_len={t}, input_size={input_size}, hidden_size={hidden_size}, "
                    f"initial_state={'random' if with_state else 'None'}"
                )
                try:
                    module_ans, module_pt = self.create_equivalent_modules(input_size, hidden_size)
                    self.check_init(module_ans, input_size, hidden_size)
                    self.clone_params(module_ans, module_pt)

                    x_shape = (n, t, input_size) if t is not None else (n, input_size)
                    x_var = rand_var(*x_shape, name="x", requires_grad=True, dtype=torch.float32)
                    state_var = self.random_state(n, hidden_size) if with_state else None

                    outs_ans = self.forward_ans(module_ans, x_var, state_var)
                    outs_pt = self.forward_pt(
                        module_pt,
                        x_var.data,
                        None if state_var is None else tuple(s.data for s in self.flatten_state(state_var)),
                    )
                    self.assertEqual(len(outs_ans), len(outs_pt))
                    for o_ans, o_pt in zip(outs_ans, outs_pt):
                        self.assertIsInstance(o_ans, ans.autograd.Variable)
                        self.assertTensorsClose(o_ans.data, o_pt)

                    # backward: loss = sum_i <out_i, dout_i>
                    douts = [torch.randn_like(o) for o in outs_pt]
                    loss_ans = sum((o * d).sum() for o, d in zip(outs_ans, douts))
                    loss_pt = sum((o * d).sum() for o, d in zip(outs_pt, douts))
                    loss_ans.backprop()
                    loss_pt.backward()
                    self.check_grads(module_ans, module_pt)
                    self.assertTensorsClose(x_var.grad, x_var.data.grad, msg="dx")
                    if state_var is not None:
                        for s in self.flatten_state(state_var):
                            self.assertTensorsClose(s.grad, s.data.grad, msg=f"d{s.name}")
                except Exception:
                    print(msg)
                    raise


class TestRNNCellModule(RecurrentModulesTest):
    configs = [(5, None, 3, 4), (13, None, 40, 30)]

    def create_equivalent_modules(self, input_size, hidden_size):
        return ans.nn.RNNCell(input_size, hidden_size), torch.nn.RNNCell(input_size, hidden_size)

    def forward_ans(self, module_ans, x, state):
        return [module_ans(x, state)]

    def forward_pt(self, module_pt, x, state):
        return [module_pt(x, None if state is None else state[0])]


class TestRNNModule(TestRNNCellModule):
    configs = [(5, 1, 3, 4), (5, 7, 3, 4), (13, 20, 40, 30)]

    def create_equivalent_modules(self, input_size, hidden_size):
        return ans.nn.RNN(input_size, hidden_size), torch.nn.RNN(input_size, hidden_size, batch_first=True)

    def forward_ans(self, module_ans, x, state):
        output, h = module_ans(x, state)
        return [output, h]

    def forward_pt(self, module_pt, x, state):
        output, h = module_pt(x, None if state is None else state[0].unsqueeze(0))
        return [output, h.squeeze(0)]


class TestLSTMCellModule(RecurrentModulesTest):
    configs = [(5, None, 3, 4), (13, None, 40, 30)]
    num_gates = 4
    is_lstm = True

    def create_equivalent_modules(self, input_size, hidden_size):
        return ans.nn.LSTMCell(input_size, hidden_size), torch.nn.LSTMCell(input_size, hidden_size)

    def forward_ans(self, module_ans, x, state):
        h, c = module_ans(x, state)
        return [h, c]

    def forward_pt(self, module_pt, x, state):
        h, c = module_pt(x, state)
        return [h, c]


class TestLSTMModule(TestLSTMCellModule):
    configs = [(5, 1, 3, 4), (5, 7, 3, 4), (13, 20, 40, 30)]

    def create_equivalent_modules(self, input_size, hidden_size):
        return ans.nn.LSTM(input_size, hidden_size), torch.nn.LSTM(input_size, hidden_size, batch_first=True)

    def forward_ans(self, module_ans, x, state):
        output, (h, c) = module_ans(x, state)
        return [output, h, c]

    def forward_pt(self, module_pt, x, state):
        state = None if state is None else tuple(s.unsqueeze(0) for s in state)
        output, (h, c) = module_pt(x, state)
        return [output, h.squeeze(0), c.squeeze(0)]


class TestClipGradNorm(ANSTestCase):
    configs = [0.1, 1.0, 1e6]

    def test_clip_grad_norm(self):
        for max_norm in self.configs:
            shapes = [(3, 4), (4,), (2, 3, 5)]
            params_ans = [ans.autograd.Variable(torch.randn(s)) for s in shapes]
            params_pt = [torch.nn.Parameter(p.data.clone()) for p in params_ans]
            for pa, pt in zip(params_ans, params_pt):
                pa.grad = torch.randn_like(pa.data)
                pt.grad = pa.grad.clone()
            extra = ans.autograd.Variable(torch.randn(2))  # parameter without gradient must be skipped
            norm_ans = ans.nn.clip_grad_norm(params_ans + [extra], max_norm)
            norm_pt = torch.nn.utils.clip_grad_norm_(params_pt, max_norm)
            self.assertTensorsClose(float(norm_ans), norm_pt.item(), msg="Returned norm differs")
            self.assertIsNone(extra.grad)
            for pa, pt in zip(params_ans, params_pt):
                self.assertTensorsClose(pa.grad, pt.grad, msg=f"max_norm={max_norm}")


class TestTokenizer(ANSTestCase):
    def test_tokenizer(self):
        tokenizer = ans.language.Tokenizer("\nhello world")
        self.assertEqual(tokenizer.vocab_size, 9)
        ids = tokenizer.encode("hello\nworld")
        self.assertIsInstance(ids, torch.Tensor)
        self.assertEqual(ids.dtype, torch.long)
        self.assertListEqual(ids.tolist(), [4, 3, 5, 5, 6, 0, 8, 6, 7, 5, 2])
        self.assertEqual(tokenizer.decode(ids), "hello\nworld")
        self.assertEqual(tokenizer.decode(ids.tolist()), "hello\nworld")
        self.assertEqual(tokenizer.decode(tokenizer.encode("")), "")


class TestMakeSequences(ANSTestCase):
    def test_implementation(self):
        self.assertNoLoops(ans.language.make_sequences)

    def test_make_sequences(self):
        for length, seq_len in [(8, 3), (10, 3), (11, 5), (1000, 7), (5, 4)]:
            ids = torch.randint(10, (length,))
            dataset = ans.language.make_sequences(ids, seq_len)
            self.assertIsInstance(dataset, torch.utils.data.TensorDataset)
            inputs, targets = dataset.tensors
            num = (length - 1) // seq_len
            self.assertTupleEqual(tuple(inputs.shape), (num, seq_len))
            self.assertTupleEqual(tuple(targets.shape), (num, seq_len))
            for i in range(num):
                self.assertListEqual(inputs[i].tolist(), ids[i * seq_len : (i + 1) * seq_len].tolist())
                self.assertListEqual(targets[i].tolist(), ids[i * seq_len + 1 : (i + 1) * seq_len + 1].tolist())


class TinyBackbone(ans.nn.Module):
    """Embedding + Linear: logits depend only on the current input token"""

    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        self.emb = ans.nn.Embedding(vocab_size, 5)
        self.fc = ans.nn.Linear(5, vocab_size)

    def forward(self, x, state=None):
        e = self.emb(x)
        N, T, D = e.data.shape
        return self.fc(e.reshape(N * T, D)).reshape(N, T, -1), state


class TestLanguageModel(ANSTestCase):
    def test_steps(self):
        ans.utils.seed_everything(0)
        vocab_size, n, t = 7, 4, 6
        backbone = TinyBackbone(vocab_size)
        optimizer = ans.nn.SGD(backbone.parameters(), learning_rate=1.0)
        model = ans.language.LanguageModel(backbone, optimizer)
        inputs = torch.randint(vocab_size, (n, t))
        targets = torch.randint(vocab_size, (n, t))

        # reference: torch
        w_emb = backbone.emb.weight.data.clone().requires_grad_()
        w_fc = backbone.fc.weight.data.clone().requires_grad_()
        b_fc = backbone.fc.bias.data.clone().requires_grad_()
        logits_pt = torch.nn.functional.embedding(inputs, w_emb) @ w_fc + b_fc
        loss_pt = torch.nn.functional.cross_entropy(logits_pt.reshape(-1, vocab_size), targets.reshape(-1))

        val_loss, val_logits = model.val_step(inputs, targets)
        self.assertIsInstance(val_loss, float)
        self.assertIsInstance(val_logits, torch.Tensor)
        self.assertTupleEqual(tuple(val_logits.shape), (n, t, vocab_size))
        self.assertTensorsClose(val_loss, loss_pt.item())
        self.assertTensorsClose(val_logits, logits_pt.detach())
        self.assertTensorsClose(backbone.emb.weight.data, w_emb.detach(), msg="val_step must not update parameters")

        loss_pt.backward()
        train_loss, train_logits = model.train_step(inputs, targets)
        self.assertIsInstance(train_loss, float)
        self.assertTensorsClose(train_loss, loss_pt.item())
        self.assertTensorsClose(train_logits, logits_pt.detach())
        self.assertTensorsClose(backbone.emb.weight.data, (w_emb - w_emb.grad).detach())
        self.assertTensorsClose(backbone.fc.weight.data, (w_fc - w_fc.grad).detach())
        self.assertTensorsClose(backbone.fc.bias.data, (b_fc - b_fc.grad).detach())


class TestLanguageModelClipping(ANSTestCase):
    def test_clipping(self):
        ans.utils.seed_everything(0)
        vocab_size, n, t, max_norm = 7, 4, 6, 1e-3
        backbone = TinyBackbone(vocab_size)
        optimizer = ans.nn.SGD(backbone.parameters(), learning_rate=1.0)
        model = ans.language.LanguageModel(backbone, optimizer, max_grad_norm=max_norm)
        params_before = [p.data.clone() for p in backbone.parameters()]
        model.train_step(torch.randint(vocab_size, (n, t)), torch.randint(vocab_size, (n, t)))
        update_norm = sum(((p.data - pb) ** 2).sum() for p, pb in zip(backbone.parameters(), params_before)) ** 0.5
        self.assertTensorsClose(update_norm, torch.tensor(max_norm), msg="Gradients were not clipped")


class FakeBackbone(ans.nn.Module):
    """
    Fake recurrent backbone for testing generation. Its state counts the number of processed tokens. With
    `logits=None`, the most probable next token is (number of processed tokens + offset) % vocab_size, otherwise the
    logits are fixed.
    """

    def __init__(self, vocab_size: int, offset: int = 0, logits: torch.Tensor | None = None) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.offset = offset
        self.logits = logits
        self.dummy = ans.autograd.Variable(torch.zeros(1))  # so that device() works

    def forward(self, x, state=None):
        if isinstance(x, ans.autograd.Variable):
            x = x.data
        n, t = x.shape
        count = 0 if state is None else state
        if self.logits is not None:
            logits = self.logits.expand(n, t, self.vocab_size).clone()
        else:
            positions = count + 1 + torch.arange(t)
            logits = 10.0 * torch.nn.functional.one_hot((positions + self.offset) % self.vocab_size, self.vocab_size)
            logits = logits.float().expand(n, t, self.vocab_size)
        return ans.autograd.Variable(logits), count + t


class TestGenerate(ANSTestCase):
    tokenizer = ans.language.Tokenizer("\nabcdefgh")

    def test_greedy(self):
        # '\nab' processed -> next index 4 ('d') with offset 1
        backbone = FakeBackbone(self.tokenizer.vocab_size, offset=1)
        self.assertEqual(ans.language.generate(backbone, self.tokenizer, "ab", temperature=0), "abdefgh")
        self.assertEqual(ans.language.generate(backbone, self.tokenizer, "ab", max_length=4, temperature=0), "abde")
        self.assertEqual(ans.language.generate(backbone, self.tokenizer, "", temperature=0), "bcdefgh")
        self.assertEqual(ans.language.generate(backbone, self.tokenizer, "abcdefg", temperature=0), "abcdefg")

    def test_temperature(self):
        torch.manual_seed(0)
        logits = torch.tensor([-1.0, 0.5, 0.0, 1.0, -0.5, 2.0, 0.0, 0.3, -2.0])
        backbone = FakeBackbone(self.tokenizer.vocab_size, logits=logits)
        num_samples = 4000
        for temperature in [0.5, 1.0, 2.0]:
            counts = torch.zeros(self.tokenizer.vocab_size)
            for _ in range(num_samples):
                text = ans.language.generate(backbone, self.tokenizer, "a", max_length=2, temperature=temperature)
                self.assertIn(len(text), (1, 2))
                counts[self.tokenizer.encode(text[1:] if len(text) > 1 else "\n")] += 1
            expected = torch.softmax(logits / temperature, dim=0)
            self.assertTensorsClose(counts / num_samples, expected, atol=0.025, rtol=0.0, msg=f"T={temperature}")


class TestCharRNN(ANSTestCase):
    def test_backbone(self):
        backbone_cls = self.params["backbone_cls"]
        for vocab_size, n, t in [(38, 3, 9), (7, 2, 5)]:
            backbone = backbone_cls(vocab_size)
            self.assertIsInstance(backbone, ans.nn.Module)
            self.assertTrue(
                any(isinstance(m, (ans.nn.RNN, ans.nn.LSTM)) for _, m in backbone.named_modules()),
                msg="Backbone must contain ans.nn.RNN or ans.nn.LSTM",
            )
            backbone.eval()
            x = torch.randint(vocab_size, (n, t)).to(backbone.device())
            logits, state = backbone(x)
            self.assertIsInstance(logits, ans.autograd.Variable)
            self.assertTupleEqual(tuple(logits.data.shape), (n, t, vocab_size))

            # processing the sequence at once must give the same result as processing it in two parts
            logits1, state1 = backbone(x[:, :2])
            logits2, _ = backbone(x[:, 2:], state1)
            self.assertTensorsClose(
                torch.cat([logits1.data, logits2.data], dim=1),
                logits.data,
                msg="Backbone does not pass the recurrent state correctly",
            )


def load_val_data(seq_len: int = 100) -> tuple[ans.language.Tokenizer, torch.Tensor, torch.Tensor]:
    train_text, val_text = ans.language.load_text(DATA_PATH)
    tokenizer = ans.language.Tokenizer(train_text + val_text)
    ids = torch.tensor([tokenizer.char_to_index[c] for c in val_text], dtype=torch.long)
    num = (len(ids) - 1) // seq_len
    inputs = ids[: num * seq_len].view(num, seq_len)
    targets = ids[1 : num * seq_len + 1].view(num, seq_len)
    return tokenizer, inputs, targets


class TestValLoss160(ANSTestCase):
    max_val_loss = 1.60

    def check_val_loss(self, model, device="cuda"):
        model.backbone.to(device=device)
        self.assertTrue(
            any(isinstance(m, (ans.nn.RNN, ans.nn.LSTM)) for _, m in model.backbone.named_modules()),
            msg="Backbone must contain ans.nn.RNN or ans.nn.LSTM",
        )
        tokenizer, inputs, targets = load_val_data()
        model.eval()
        total_loss = 0.0
        batch_size = 200
        for i in range(0, len(inputs), batch_size):
            x, y = inputs[i : i + batch_size].to(device), targets[i : i + batch_size].to(device)
            logits, _ = model.backbone(x)
            N, T, V = logits.data.shape
            self.assertEqual(V, tokenizer.vocab_size)
            loss = torch.nn.functional.cross_entropy(logits.data.reshape(N * T, V), y.reshape(-1), reduction="sum")
            total_loss += loss.item()
        val_loss = total_loss / targets.numel()
        print(f"validation loss: {val_loss:.4f} nats/char")
        self.assertLessEqual(val_loss, self.max_val_loss)

    def test_val_loss(self):
        if not os.path.isfile(MODEL_PATH):
            with open(MODEL_PATH.replace(".pt", ".gdrive")) as f:
                model_link = f.read().strip()
            file_id = re.search(r"[a-zA-Z0-9_-]{33,}", model_link).group()
            gdown.download(f"https://drive.google.com/uc?id={file_id}", MODEL_PATH, quiet=False)
        model = ans.language.LanguageModel.load(MODEL_PATH)
        try:
            self.check_val_loss(model, device="cuda")
        except RuntimeError:
            print("device='cuda' not available/implemented")
            self.check_val_loss(model, device="cpu")


class TestValLoss145(TestValLoss160):
    max_val_loss = 1.45


class TestValLoss138(TestValLoss160):
    max_val_loss = 1.38
