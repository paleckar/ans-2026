import os

import numpy as np
import torch
import torchvision
from PIL import Image

import ans
from tests import ANSTestCase


def _load_rgb(path: str, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if size is not None:
        image = image.resize(size, Image.Resampling.BILINEAR)
    return np.array(image)


def _rgb_to_tensor(rgb: np.ndarray, device: str = "cpu") -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float().div(255.0).to(device)


def _mse(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    return float(np.mean((rgb1.astype(np.float64) - rgb2.astype(np.float64)) ** 2))


def _small_classifier(in_channels: int, height: int, width: int, num_classes: int) -> ans.nn.Sequential:
    return ans.nn.Sequential(
        ans.nn.Conv2d(in_channels, 8, 3, padding=1),
        ans.nn.ReLU(),
        ans.nn.MaxPool2d(2),
        ans.nn.Conv2d(8, 16, 3, padding=1),
        ans.nn.ReLU(),
        ans.nn.MaxPool2d(2),
        ans.nn.Flatten(),
        ans.nn.Linear(16 * (height // 4) * (width // 4), num_classes),
    )


def _torch_forward(model: ans.nn.Sequential, x: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
    """Reference forward pass of a small ans.nn.Sequential in PyTorch with given parameters"""
    F = torch.nn.functional
    for i, layer in enumerate(model.layers):
        if isinstance(layer, ans.nn.Conv2d):
            x = F.conv2d(x, params[f"{i}.weight"], params[f"{i}.bias"], padding=layer.padding)
        elif isinstance(layer, ans.nn.ReLU):
            x = F.relu(x)
        elif isinstance(layer, ans.nn.MaxPool2d):
            x = F.max_pool2d(x, layer.kernel_size)
        elif isinstance(layer, ans.nn.Flatten):
            x = x.flatten(1)
        elif isinstance(layer, ans.nn.Linear):
            x = x @ params[f"{i}.weight"] + params[f"{i}.bias"]
        else:
            raise TypeError(f"Unsupported layer {layer}")
    return x


class TestPredict(ANSTestCase):
    configs = [
        ((1, 3, 16, 16), 10),
        ((4, 3, 20, 12), 7),
    ]

    def test_predict(self):
        predict_fn = self.params["predict_fn"]
        torch.manual_seed(0)
        for (n, c, h, w), num_classes in self.configs:
            with self.subTest(shape=(n, c, h, w), num_classes=num_classes):
                model = _small_classifier(c, h, w, num_classes)
                model.eval()
                image = torch.rand(n, c, h, w)
                probs = predict_fn(model, image)
                self.assertIsInstance(probs, torch.Tensor, msg="Probabilities must be torch.Tensor")
                self.assertTupleEqual(tuple(probs.shape), (n, num_classes))
                params = {name: p.data for name, p in model.named_parameters()}
                expected = _torch_forward(model, image, params).softmax(dim=1)
                self.assertTensorsClose(probs, expected, rtol=1e-4, atol=1e-6)


class TestInputGradient(ANSTestCase):
    configs = [
        ((1, 3, 16, 16), 10),
        ((1, 3, 20, 12), 7),
    ]

    def test_implementation(self):
        input_gradient_fn = self.params["input_gradient_fn"]
        self.assertCalling(input_gradient_fn, ["backprop"])
        self.assertNotCalling(input_gradient_fn, ["backward", "grad"])

    def test_input_gradient(self):
        input_gradient_fn = self.params["input_gradient_fn"]
        torch.manual_seed(0)
        for (n, c, h, w), num_classes in self.configs:
            model = _small_classifier(c, h, w, num_classes)
            model.eval()
            image = torch.rand(n, c, h, w)
            for target in range(num_classes):
                with self.subTest(shape=(n, c, h, w), target=target):
                    # called twice to detect accumulation of parameter gradients
                    input_gradient_fn(model, image, target)
                    grad = input_gradient_fn(model, image, target)
                    self.assertIsInstance(grad, torch.Tensor, msg="Gradient must be torch.Tensor")
                    self.assertTupleEqual(tuple(grad.shape), (n, c, h, w))

                    x = image.clone().requires_grad_()
                    params = {name: p.data.clone().requires_grad_() for name, p in model.named_parameters()}
                    logits = _torch_forward(model, x, params)
                    loss = torch.nn.functional.cross_entropy(logits, torch.full((n,), target))
                    loss.backward()
                    self.assertTensorsClose(grad, x.grad, rtol=1e-4, atol=1e-7)

                    for name, p in model.named_parameters():
                        self.assertIsNotNone(p.grad, msg=f"Missing gradient of parameter {name}")
                        self.assertTensorsClose(
                            p.grad,
                            params[name].grad,
                            rtol=1e-4,
                            atol=1e-7,
                            msg=f"Gradient of parameter {name} is wrong; did you call model.zero_grad()?",
                        )


class TestAdversarialSmall(ANSTestCase):
    image_path = "../data/happy-green-frog.jpg"
    checkpoint_path = "../data/vgg11_imagenet.pt"
    adversarial_path = "../output/adversarial_small.png"
    size = (224, 224)
    max_mse = 1.0
    min_prob = 0.99
    num_top_forbidden = 10
    forbidden_classes = set(range(25, 69))  # amphibians and reptiles

    @classmethod
    def reference_model(cls, device: str) -> torch.nn.Module:
        """torchvision VGG11 with weights loaded from the checkpoint of ans VGG11"""
        model = torchvision.models.vgg11(weights=None)
        state = {}
        for name, tensor in torch.load(cls.checkpoint_path, weights_only=True).items():
            if name.startswith("classifier.") and name.endswith(".weight"):
                tensor = tensor.t()  # ans.nn.Linear computes x @ W + b
            state[name] = tensor
        model.load_state_dict(state)
        return model.eval().to(device)

    @staticmethod
    def predict(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor((0.485, 0.456, 0.406), device=x.device).view(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), device=x.device).view(1, 3, 1, 1)
        with torch.no_grad():
            return model((x - mean) / std).softmax(dim=1)[0]

    def test_adversarial(self):
        self.assertTrue(os.path.isfile(self.adversarial_path), msg=f"File {self.adversarial_path} not found")
        orig_rgb = _load_rgb(self.image_path, size=self.size)
        adv_rgb = _load_rgb(self.adversarial_path)
        self.assertTupleEqual(adv_rgb.shape, orig_rgb.shape, msg="Adversarial image must have the same size")

        mse = _mse(orig_rgb, adv_rgb)
        self.assertLess(mse, self.max_mse, msg=f"Adversarial image too different from the original (MSE={mse:.3f})")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = self.reference_model(device)
        orig_probs = self.predict(model, _rgb_to_tensor(orig_rgb, device=device))
        adv_probs = self.predict(model, _rgb_to_tensor(adv_rgb, device=device))

        target = adv_probs.argmax().item()
        forbidden = self.forbidden_classes | set(orig_probs.topk(self.num_top_forbidden).indices.tolist())
        classes = torchvision.models.VGG11_Weights.IMAGENET1K_V1.meta["categories"]
        self.assertNotIn(target, forbidden, msg=f"Target class {target} ({classes[target]}) is too similar")
        self.assertGreaterEqual(
            adv_probs[target].item(),
            self.min_prob,
            msg=f"Probability of {target} ({classes[target]}) is {adv_probs[target].item():.4f} < {self.min_prob}",
        )


class TestGradCAM(ANSTestCase):
    configs = [
        ((1, 3, 16, 16), 10),
        ((1, 3, 20, 12), 7),
    ]

    def test_implementation(self):
        grad_cam_fn = self.params["grad_cam_fn"]
        self.assertCalling(grad_cam_fn, ["backprop"])
        self.assertNotCalling(grad_cam_fn, ["backward", "grad"])

    @staticmethod
    def create_networks(in_channels: int, height: int, width: int, num_classes: int):
        features = ans.nn.Sequential(
            ans.nn.Conv2d(in_channels, 8, 3, padding=1),
            ans.nn.ReLU(),
            ans.nn.MaxPool2d(2),
            ans.nn.Conv2d(8, 16, 3, padding=1),
            ans.nn.ReLU(),
        )
        head = ans.nn.Sequential(
            ans.nn.MaxPool2d(2),
            ans.nn.Flatten(),
            ans.nn.Linear(16 * (height // 4) * (width // 4), num_classes),
        )
        return features, head

    @staticmethod
    def reference_grad_cam(features, head, image: torch.Tensor, target: int) -> torch.Tensor:
        conv1, _, _, conv2, _ = features.layers
        _, _, linear = head.layers
        F = torch.nn.functional
        x = F.max_pool2d(F.relu(F.conv2d(image, conv1.weight.data, conv1.bias.data, padding=1)), 2)
        activations = F.relu(F.conv2d(x, conv2.weight.data, conv2.bias.data, padding=1)).requires_grad_()
        logits = F.max_pool2d(activations, 2).flatten(1) @ linear.weight.data + linear.bias.data
        (grads,) = torch.autograd.grad(logits[0, target], activations)
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations.detach()).sum(dim=1, keepdim=True).relu()
        return F.interpolate(cam, size=image.shape[2:], mode="bilinear", align_corners=False)[0, 0]

    def test_grad_cam(self):
        grad_cam_fn = self.params["grad_cam_fn"]
        torch.manual_seed(0)
        for (n, c, h, w), num_classes in self.configs:
            features, head = self.create_networks(c, h, w, num_classes)
            image = torch.rand(n, c, h, w)
            for target in range(num_classes):
                with self.subTest(shape=(n, c, h, w), target=target):
                    cam = grad_cam_fn(features, head, image, target)
                    self.assertIsInstance(cam, torch.Tensor, msg="Grad-CAM must be torch.Tensor")
                    self.assertTupleEqual(tuple(cam.shape), (h, w), msg="Grad-CAM must have the same size as the image")
                    expected = self.reference_grad_cam(features, head, image, target)
                    self.assertTensorsClose(cam, expected, rtol=1e-4, atol=1e-6)
