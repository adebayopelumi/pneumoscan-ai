import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


def generate_gradcam(model, input_tensor, predicted_class, rgb_image_float):
    """Returns (overlay_rgb_uint8, grayscale_cam_float).

    The overlay blends the CAM with the X-ray and is for display only; the
    grayscale CAM is the raw activation map and is what any analysis of *where*
    the model looked should use.
    """
    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(predicted_class)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
    visualization = show_cam_on_image(rgb_image_float, grayscale_cam, use_rgb=True)
    return visualization, grayscale_cam
