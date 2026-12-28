import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
from tensorflow import keras

st.set_page_config(page_title="Digit Recognizer", page_icon="✏️")


@st.cache_resource
def load_model():
    return keras.models.load_model("mnist_model.keras")


def preprocess(img):
    """Turn a white-on-black grayscale image into MNIST format.

    MNIST digits fit in a 20x20 box, centred by centre of mass on a 28x28 canvas.
    Returns None if the image is blank.
    """
    arr = np.array(img, dtype=np.float32)
    arr[arr < 50] = 0  # remove faint background noise
    if arr.max() == 0:
        return None

    # Crop to the digit
    rows, cols = np.nonzero(arr)
    arr = arr[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    # Resize the longest side to 20 pixels, keeping the aspect ratio
    h, w = arr.shape
    scale = 20 / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    digit = np.array(
        Image.fromarray(arr.astype(np.uint8)).resize(size, Image.Resampling.LANCZOS),
        dtype=np.float32,
    )

    # Place it so the centre of mass sits in the middle
    h, w = digit.shape
    ys, xs = np.indices(digit.shape)
    cy = (ys * digit).sum() / digit.sum()
    cx = (xs * digit).sum() / digit.sum()
    top = int(np.clip(round(13.5 - cy), 0, 28 - h))
    left = int(np.clip(round(13.5 - cx), 0, 28 - w))
    out = np.zeros((28, 28), dtype=np.float32)
    out[top:top + h, left:left + w] = digit

    return out / 255.0  # same scaling as in training


def show_prediction(x):
    probs = load_model().predict(x.reshape(1, 28, 28), verbose=0)[0]
    digit = int(probs.argmax())

    left, right = st.columns(2)
    left.metric("Prediction", digit)
    left.metric("Confidence", f"{probs[digit]:.1%}")
    right.caption("What the model sees")
    right.image(x, width=140, clamp=True)

    st.bar_chart({"probability": probs.tolist()})


st.title("✏️ Handwritten Digit Recognizer")
st.write("A neural network trained on MNIST. Draw or upload a single digit (0-9).")

draw_tab, upload_tab = st.tabs(["Draw", "Upload"])

with draw_tab:
    canvas = st_canvas(
        stroke_width=20,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        return_image_data=True,
        key="canvas",
    )
    if canvas.image_data is not None:
        rgba = Image.fromarray(np.asarray(canvas.image_data).astype(np.uint8))
        x = preprocess(rgba.convert("L"))
        if x is None:
            st.info("Draw a digit in the black box.")
        else:
            show_prediction(x)

with upload_tab:
    file = st.file_uploader("Image of one digit", type=["png", "jpg", "jpeg"])
    if file:
        img = ImageOps.exif_transpose(Image.open(file)).convert("L")
        st.image(img, width=200)
        arr = np.array(img, dtype=np.float32)
        # MNIST is white on black, so invert dark-on-light images
        if np.median(arr) > 127:
            arr = 255 - arr
        # Subtract the paper/background shade and stretch the contrast
        arr = np.clip(arr - np.median(arr), 0, None)
        if arr.max() > 0:
            arr = arr * 255 / arr.max()
        x = preprocess(Image.fromarray(arr.astype(np.uint8)))
        if x is None:
            st.warning("No digit found in this image.")
        else:
            show_prediction(x)