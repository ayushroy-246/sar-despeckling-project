
import streamlit as st
import numpy as np
import torch
from PIL import Image
from io import BytesIO
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import config
from train import load_model


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SAR Image Despeckling",
    page_icon="🛰️",
    layout="wide"
)

st.title("SAR Image Despeckling")
st.write(
    "Self-Supervised Despeckling using U-Net "
    "and Exact Gamma Statistics"
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def get_model(loss_name, looks, device_name):

    device = torch.device(device_name)

    model = load_model(
        loss_name,
        looks,
        config.BASE_CH,
        device,
        corr_sigma=0.0
    )

    model.eval()
    return model


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def prepare_clean_image(uploaded_file):

    image = Image.open(uploaded_file).convert("L")

    image = np.asarray(image, dtype=np.float32) / 255.0

    image = config.LOW + (config.HIGH - config.LOW) * image

    height, width = image.shape

    height = (height // 8) * 8
    width = (width // 8) * 8

    image = image[:height, :width]

    if height < 8 or width < 8:
        raise ValueError("Image dimensions must be at least 8 x 8.")

    return image


def prepare_real_sar(uploaded_file, image_format):

    # This initial real-SAR loader handles single-band images.
    if uploaded_file.name.lower().endswith((".tif", ".tiff")):

        try:
            import rasterio

            with rasterio.open(uploaded_file) as src:

                if src.count < 1:
                    raise ValueError("No image band found.")

                image = src.read(1).astype(np.float32)

                nodata = src.nodata

                if nodata is not None:
                    image[image == nodata] = np.nan

        except ImportError:
            raise ImportError(
                "Please install rasterio to read TIFF files: "
                "pip install rasterio"
            )

    else:

        image = np.asarray(
            Image.open(uploaded_file).convert("L"),
            dtype=np.float32
        )

    if not np.isfinite(image).all():
        raise ValueError(
            "Image contains invalid or NoData pixels. "
            "Please upload a valid single-band crop."
        )

    if image_format == "Amplitude":
        image = image ** 2

    elif image_format == "dB":
        image = 10 ** (image / 10.0)

    elif image_format == "Linear Intensity":
        pass

    image = np.maximum(image, 1e-8)

    height, width = image.shape

    height = (height // 8) * 8
    width = (width // 8) * 8

    image = image[:height, :width]

    if height < 8 or width < 8:
        raise ValueError("Image dimensions must be at least 8 x 8.")

    # Approximate intensity normalization.
    scale = float(np.mean(image)) / 0.4

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid image intensity scale.")

    image = image / scale

    image = np.clip(image, 1e-3, 1.0)

    return image, scale


# --------------------------------------------------
# U-NET INFERENCE
# --------------------------------------------------

def despeckle(noisy_image, model, device):

    input_tensor = torch.from_numpy(
        noisy_image.astype(np.float32)
    )

    input_tensor = input_tensor.unsqueeze(0).unsqueeze(0)
    input_tensor = input_tensor.to(device)

    with torch.no_grad():

        prediction = model(torch.log(input_tensor))

        prediction = torch.exp(prediction)

    result = prediction.squeeze().cpu().numpy()

    return result


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Demonstration Settings")

mode = st.sidebar.radio(
    "Select demonstration mode",
    [
        "Synthetic Speckle Demonstration",
        "Real SAR Image Demonstration"
    ]
)

loss_name = st.sidebar.selectbox(
    "Select loss function",
    ["gamma", "corrected", "naive"],
    format_func=lambda x: {
        "gamma": "Gamma NLL",
        "corrected": "Corrected Log-MSE",
        "naive": "Naive Log-MSE"
    }[x]
)

looks = st.sidebar.selectbox(
    "Number of looks (L)",
    [1, 4]
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

st.sidebar.write(f"Device: {device}")


# --------------------------------------------------
# SYNTHETIC DEMONSTRATION
# --------------------------------------------------

if mode == "Synthetic Speckle Demonstration":

    st.subheader("Synthetic Speckle Demonstration")

    st.info(
        "Upload a clean grayscale image. "
        "The application will generate synthetic Gamma speckle."
    )

    uploaded_file = st.file_uploader(
        "Upload clean image",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        key="synthetic_upload"
    )

    if uploaded_file is not None:

        try:

            clean_image = prepare_clean_image(uploaded_file)

            st.image(
                clean_image,
                caption="Original clean image",
                clamp=True,
                width=400
            )

            if st.button(
                "Generate Speckle and Despeckle",
                type="primary"
            ):

                with st.spinner("Processing image..."):

                    rng = np.random.default_rng(42)

                    speckle = rng.gamma(
                        shape=looks,
                        scale=1.0 / looks,
                        size=clean_image.shape
                    ).astype(np.float32)

                    noisy_image = clean_image * speckle

                    model = get_model(
                        loss_name,
                        looks,
                        str(device)
                    )

                    output_image = despeckle(
                        noisy_image,
                        model,
                        device
                    )

                noisy_psnr = peak_signal_noise_ratio(
                    clean_image,
                    noisy_image,
                    data_range=1.0
                )

                output_psnr = peak_signal_noise_ratio(
                    clean_image,
                    output_image,
                    data_range=1.0
                )

                noisy_ssim = structural_similarity(
                    clean_image,
                    noisy_image,
                    data_range=1.0
                )

                output_ssim = structural_similarity(
                    clean_image,
                    output_image,
                    data_range=1.0
                )

                st.success("Despeckling completed!")

                st.subheader("Image Comparison")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.image(
                        clean_image,
                        caption="Clean Image",
                        clamp=True,
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        noisy_image,
                        caption="Noisy Image",
                        clamp=True,
                        use_container_width=True
                    )

                with col3:
                    st.image(
                        np.clip(output_image, 0, 1),
                        caption="Despeckled Image",
                        clamp=True,
                        use_container_width=True
                    )

                st.subheader("Performance Metrics")

                c1, c2 = st.columns(2)

                with c1:
                    st.write("**PSNR (dB)**")
                    st.write(f"Noisy: {noisy_psnr:.3f}")
                    st.write(f"Despeckled: {output_psnr:.3f}")

                with c2:
                    st.write("**SSIM**")
                    st.write(f"Noisy: {noisy_ssim:.4f}")
                    st.write(f"Despeckled: {output_ssim:.4f}")

                output_uint8 = (
                    np.clip(output_image, 0, 1) * 255
                ).astype(np.uint8)

                buffer = BytesIO()

                Image.fromarray(output_uint8).save(
                    buffer,
                    format="PNG"
                )

                st.download_button(
                    "Download Despeckled Image",
                    data=buffer.getvalue(),
                    file_name="synthetic_despeckled.png",
                    mime="image/png"
                )

        except Exception as error:
            st.error(str(error))


# --------------------------------------------------
# REAL SAR DEMONSTRATION
# --------------------------------------------------

else:

    st.subheader("Real SAR Image Demonstration")

    st.warning(
        "Upload an already noisy SAR image. "
        "No additional synthetic speckle will be generated."
    )

    image_format = st.selectbox(
        "Input image format",
        [
            "Linear Intensity",
            "Amplitude",
            "dB"
        ]
    )

    uploaded_file = st.file_uploader(
        "Upload real SAR image",
        type=["tif", "tiff", "png", "jpg", "jpeg"],
        key="real_sar_upload"
    )

    st.caption(
        "For quantitative real-SAR evaluation, a clean reference "
        "image is required. This demo does not calculate PSNR or SSIM."
    )

    if uploaded_file is not None:

        try:

            real_image, scale = prepare_real_sar(
                uploaded_file,
                image_format
            )

            st.image(
                real_image,
                caption="Input noisy SAR image (normalized)",
                clamp=True,
                width=500
            )

            if st.button(
                "Despeckle Real SAR Image",
                type="primary"
            ):

                with st.spinner("Running trained U-Net..."):

                    model = get_model(
                        loss_name,
                        looks,
                        str(device)
                    )

                    output_image = despeckle(
                        real_image,
                        model,
                        device
                    )

                st.success("Processing completed!")

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        real_image,
                        caption="Original Noisy SAR",
                        clamp=True,
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        np.clip(output_image, 0, 1),
                        caption="Despeckled SAR",
                        clamp=True,
                        use_container_width=True
                    )

                st.subheader("Output Information")

                st.write(
                    "Mean intensity before:",
                    f"{np.mean(real_image):.4f}"
                )

                st.write(
                    "Mean intensity after:",
                    f"{np.mean(output_image):.4f}"
                )

                # Restore the approximate original intensity scale.
                restored_output = output_image * scale

                output_uint8 = (
                    np.clip(restored_output, 0, 1) * 255
                ).astype(np.uint8)

                buffer = BytesIO()

                Image.fromarray(output_uint8).save(
                    buffer,
                    format="PNG"
                )

                st.download_button(
                    "Download Despeckled SAR Image",
                    data=buffer.getvalue(),
                    file_name="real_sar_despeckled.png",
                    mime="image/png"
                )

        except Exception as error:
            st.error(str(error))
            st.exception(error)


# --------------------------------------------------
# PROJECT DISCLAIMER
# --------------------------------------------------

st.divider()

st.caption(
    "Research demonstration: Models were trained using "
    "synthetic Gamma speckle on grayscale optical images. "
    "Performance on real SAR imagery has not yet been validated."
)
