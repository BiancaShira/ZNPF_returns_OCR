import streamlit as st
import pandas as pd
from pathlib import Path
import tempfile
import shutil
import zipfile
import io
import time
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
import numpy as np

# Import functions from your pipeline
from pipeline import (
    detect_text_area_headless,
    convert_to_b_w_opencv_array,
    extract_table_from_image,
    save_data_with_metadata_csv
)

# ----------------------------
# Streamlit Page Config
# ----------------------------
st.set_page_config(page_title="Document Data Extractor", layout="wide")
st.title("Document Data Extraction Tool")
st.caption("Upload scanned payrolls or provide a folder path - extract tables and metadata automatically.")

# ----------------------------
# Sidebar Configuration
# ----------------------------
st.sidebar.header("Settings")

input_mode = st.sidebar.radio(
    "Choose Input Mode",
    ["Upload Files", "Folder Path"],
    index=0
)

model = st.sidebar.selectbox(
    "Choose AI Model",
    ["qwen2.5vl:7b", "qwen3-vl:2b", "blaifa/Nanonets-OCR-s:latest", "richardyoung/olmocr2:7b-q8"],
    index=0
)

detection_method = st.sidebar.selectbox(
    "Text Detection Method",
    ["ocr", "contour", "projection", "combined"],
    index=0
)

extraction_method = st.sidebar.selectbox(
    "Extraction Method",
    ["auto", "csv", "list", "chunks"],
    index=1
)

delete_bw = st.sidebar.checkbox("Delete temporary B/W images after processing", value=True)

st.sidebar.markdown("---")

# ----------------------------
# Image Editing Tools
# ----------------------------
def image_editing_interface(image_pil, key_prefix):
    """Provide image editing interface with preview and zoom/pan capabilities."""
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("**Edit Controls**")
        
        # Brightness adjustment
        brightness = st.slider(
            "Brightness",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
            key=f"brightness_{key_prefix}"
        )
        
        # Contrast adjustment
        contrast = st.slider(
            "Contrast",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
            key=f"contrast_{key_prefix}"
        )
        
        # Sharpness adjustment
        sharpness = st.slider(
            "Sharpness",
            min_value=0.0,
            max_value=2.0,
            value=1.0,
            step=0.1,
            key=f"sharpness_{key_prefix}"
        )
        
        # Rotation
        rotation = st.slider(
            "Rotation (degrees)",
            min_value=-30,
            max_value=30,
            value=0,
            step=1,
            key=f"rotation_{key_prefix}"
        )
        
        # Blur adjustment
        blur = st.slider(
            "Blur (0 = none)",
            min_value=0,
            max_value=5,
            value=0,
            step=1,
            key=f"blur_{key_prefix}"
        )
        
        reset_button = st.button("Reset Image", key=f"reset_{key_prefix}")
    
    with col2:
        st.markdown("**Preview with Zoom & Pan**")
        
        # Apply adjustments
        edited_image = image_pil.copy()
        
        if brightness != 1.0:
            enhancer = ImageEnhance.Brightness(edited_image)
            edited_image = enhancer.enhance(brightness)
        
        if contrast != 1.0:
            enhancer = ImageEnhance.Contrast(edited_image)
            edited_image = enhancer.enhance(contrast)
        
        if sharpness != 1.0:
            enhancer = ImageEnhance.Sharpness(edited_image)
            edited_image = enhancer.enhance(sharpness)
        
        if rotation != 0:
            edited_image = edited_image.rotate(rotation, expand=True, resample=Image.Resampling.BICUBIC)
        
        if blur > 0:
            edited_image = edited_image.filter(ImageFilter.GaussianBlur(radius=blur))
        
        # Zoom and pan controls
        zoom_col, pan_col = st.columns(2)
        
        with zoom_col:
            zoom_level = st.slider(
                "🔍 Zoom Level",
                min_value=1.0,
                max_value=5.0,
                value=1.0,
                step=0.5,
                key=f"zoom_{key_prefix}"
            )
        
        with pan_col:
            st.markdown("**Pan Controls:**")
            pan_up = st.slider("↑ Up/Down", -100, 100, 0, key=f"pan_y_{key_prefix}")
            pan_left = st.slider("← Left/Right", -100, 100, 0, key=f"pan_x_{key_prefix}")
        
        # Apply zoom
        if zoom_level > 1.0:
            # Zoom in on center
            width, height = edited_image.size
            zoom_width = int(width / zoom_level)
            zoom_height = int(height / zoom_level)
            
            left = max(0, (width - zoom_width) // 2 - pan_left)
            top = max(0, (height - zoom_height) // 2 - pan_up)
            right = min(width, left + zoom_width)
            bottom = min(height, top + zoom_height)
            
            display_image = edited_image.crop((left, top, right, bottom))
        else:
            display_image = edited_image
        
        # Display preview
        st.image(display_image, use_container_width=True)
        
        st.caption(f"Zoom: {zoom_level:.1f}x | Current zoom and pan adjustments applied")
        
        download_edited = st.download_button(
            label="Download Edited Image",
            data=get_image_download_bytes(edited_image),
            file_name=f"edited_{key_prefix}.png",
            mime="image/png",
            key=f"download_{key_prefix}"
        )
    
    return edited_image, reset_button


def get_image_download_bytes(image):
    """Convert PIL image to bytes for download."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def encode_image_to_base64(image_pil):
    """Convert PIL image to base64 string for embedding in HTML."""
    buf = io.BytesIO()
    image_pil.save(buf, format="PNG")
    buf.seek(0)
    import base64
    return base64.b64encode(buf.read()).decode()


# ----------------------------
# Process Files Function
# ----------------------------
def process_files(file_list, output_parent_dir):
    """Process a list of file paths."""
    total_files = len(file_list)
    st.success(f"{total_files} file(s) to process.")
    
    progress_bar = st.progress(0)
    status_text = st.empty()

    output_dir = Path(tempfile.mkdtemp(dir=output_parent_dir))
    csv_files = []
    processed_results = []

    for i, file_path in enumerate(file_list, start=1):
        file_path = Path(file_path)
        status_text.text(f"Processing {i}/{total_files}: {file_path.name}")
        progress_bar.progress(i / total_files)

        try:
            # Step 1: Detect & crop
            bbox, cropped = detect_text_area_headless(
                str(file_path),
                method=detection_method
            )

            # Step 2: Convert to black & white
            bw_array, bw_path = convert_to_b_w_opencv_array(
                cropped,
                out_path=str(output_dir / f"bw_{file_path.stem}.png")
            )

            # Step 3: Extract data & metadata
            data, metadata = extract_table_from_image(
                str(bw_path),
                model=model,
                method=extraction_method
            )

            # Step 4: Display results with image editing
            st.subheader(f"{file_path.name}")
            
            # Show cropped image with editing interface
            cropped_pil = Image.fromarray(cropped[:, :, ::-1])  # BGR to RGB
            edited_cropped, reset = image_editing_interface(cropped_pil, file_path.stem)
            
            if metadata:
                st.markdown("**Extracted Metadata:**")
                st.json(metadata)

            if data:
                df = pd.DataFrame(data)
                
                st.markdown("---")
                st.markdown("**Extracted Table & Image Confirmation:**")
                
                # Create interactive zoom-pan HTML viewer for image
                img_array = np.array(cropped_pil)
                
                # Embed interactive image viewer
                image_viewer_html = f"""
                <style>
                    .image-container {{
                        width: 100%;
                        height: 500px;
                        border: 2px solid #ddd;
                        overflow: auto;
                        position: relative;
                        background-color: #f5f5f5;
                    }}
                    .image-viewer {{
                        display: inline-block;
                        cursor: grab;
                    }}
                    .image-viewer:active {{
                        cursor: grabbing;
                    }}
                    .zoom-controls {{
                        position: absolute;
                        top: 10px;
                        right: 10px;
                        background: white;
                        padding: 10px;
                        border-radius: 5px;
                        box-shadow: 0 2px 5px rgba(0,0,0,0.2);
                        z-index: 100;
                    }}
                    .zoom-btn {{
                        padding: 5px 10px;
                        margin: 2px;
                        cursor: pointer;
                        border: 1px solid #ddd;
                        background: white;
                        border-radius: 3px;
                    }}
                    .zoom-btn:hover {{
                        background: #f0f0f0;
                    }}
                </style>
                <div class="image-container" id="imageContainer">
                    <img id="zoomImage" class="image-viewer" src="data:image/png;base64,{encode_image_to_base64(cropped_pil)}" style="max-width: none; display: block;">
                    <div class="zoom-controls">
                        <button class="zoom-btn" onclick="zoomImage(1.2)">🔍+</button>
                        <button class="zoom-btn" onclick="zoomImage(0.8)">🔍-</button>
                        <button class="zoom-btn" onclick="resetZoom()">Reset</button>
                        <div style="font-size: 12px; margin-top: 5px; text-align: center;">
                            <span id="zoomLevel">100%</span>
                        </div>
                    </div>
                </div>
                <script>
                    let currentZoom = 1;
                    const image = document.getElementById('zoomImage');
                    const container = document.getElementById('imageContainer');
                    const zoomLevel = document.getElementById('zoomLevel');
                    let isDragging = false;
                    let startX, startY, scrollLeft, scrollTop;
                    
                    function zoomImage(factor) {{
                        currentZoom *= factor;
                        currentZoom = Math.max(0.5, Math.min(currentZoom, 5));
                        image.style.width = (image.naturalWidth * currentZoom) + 'px';
                        image.style.height = 'auto';
                        zoomLevel.textContent = Math.round(currentZoom * 100) + '%';
                    }}
                    
                    function resetZoom() {{
                        currentZoom = 1;
                        image.style.width = '100%';
                        image.style.height = 'auto';
                        container.scrollLeft = 0;
                        container.scrollTop = 0;
                        zoomLevel.textContent = '100%';
                    }}
                    
                    container.addEventListener('mousedown', (e) => {{
                        isDragging = true;
                        startX = e.pageX - container.offsetLeft;
                        startY = e.pageY - container.offsetTop;
                        scrollLeft = container.scrollLeft;
                        scrollTop = container.scrollTop;
                    }});
                    
                    container.addEventListener('mouseleave', () => {{
                        isDragging = false;
                    }});
                    
                    container.addEventListener('mouseup', () => {{
                        isDragging = false;
                    }});
                    
                    container.addEventListener('mousemove', (e) => {{
                        if (!isDragging) return;
                        e.preventDefault();
                        const x = e.pageX - container.offsetLeft;
                        const y = e.pageY - container.offsetTop;
                        const walkX = (x - startX) * 1;
                        const walkY = (y - startY) * 1;
                        container.scrollLeft = scrollLeft - walkX;
                        container.scrollTop = scrollTop - walkY;
                    }});
                    
                    // Wheel zoom
                    container.addEventListener('wheel', (e) => {{
                        if (e.ctrlKey) {{
                            e.preventDefault();
                            zoomImage(e.deltaY > 0 ? 0.9 : 1.1);
                        }}
                    }});
                </script>
                """
                
                # Create two columns
                img_col, table_col = st.columns([1, 1.5], gap="medium")
                
                with img_col:
                    st.markdown("**📄 Original Image (Click & Drag to Move)**")
                    st.html(image_viewer_html)
                    st.caption("💡 Tip: Click & drag to pan | Buttons to zoom | Ctrl+Scroll wheel to zoom")
                
                with table_col:
                    st.markdown("**📊 Extracted Table (Editable)**")
                    edited_df = st.data_editor(
                        df,
                        num_rows="dynamic",
                        use_container_width=True,
                        height=500
                    )

                csv_buffer = io.StringIO()
                edited_df.to_csv(csv_buffer, index=False)
                csv_data = csv_buffer.getvalue()
                csv_path = output_dir / f"{file_path.stem}.csv"
                with open(csv_path, "w", encoding="utf-8") as f:
                    f.write(csv_data)
                csv_files.append(csv_path)

                st.download_button(
                    label="Download CSV",
                    data=csv_data,
                    file_name=f"{file_path.stem}.csv",
                    mime="text/csv",
                    key=f"csv_{file_path.stem}"
                )
                
                processed_results.append({
                    "file": file_path.name,
                    "records": len(edited_df),
                    "status": "✓ Success"
                })
            else:
                st.warning("No table data extracted.")
                processed_results.append({
                    "file": file_path.name,
                    "records": 0,
                    "status": "⚠ No data"
                })

            # Step 5: Delete temporary B/W if enabled
            if delete_bw:
                bw_file = Path(bw_path)
                if bw_file.exists():
                    bw_file.unlink()

            time.sleep(0.3)

        except Exception as e:
            st.error(f"Error processing {file_path.name}: {e}")
            processed_results.append({
                "file": file_path.name,
                "records": 0,
                "status": "✗ Error"
            })

    progress_bar.progress(1.0)
    status_text.text("All files processed successfully!")

    # Summary
    if processed_results:
        st.markdown("---")
        st.subheader("Processing Summary")
        summary_df = pd.DataFrame(processed_results)
        st.dataframe(summary_df, use_container_width=True)

    # ----------------------------
    # Zip All CSVs for Download
    # ----------------------------
    if csv_files:
        st.markdown("---")
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zipf:
            for csv_file in csv_files:
                zipf.write(csv_file, arcname=csv_file.name)
        zip_buffer.seek(0)

        st.download_button(
            label="📦 Download All Results as ZIP",
            data=zip_buffer,
            file_name="extracted_results.zip",
            mime="application/zip",
            key="download_all_zip"
        )


# ----------------------------
# Main Application Logic
# ----------------------------
if input_mode == "Upload Files":
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more document images",
        type=["jpg", "jpeg", "png", "tiff", "bmp"],
        accept_multiple_files=True
    )

    if uploaded_files:
        temp_output_dir = Path(tempfile.gettempdir())
        
        # Create temporary files from uploads
        temp_files = []
        for uploaded in uploaded_files:
            temp_path = temp_output_dir / uploaded.name
            with open(temp_path, "wb") as f:
                f.write(uploaded.getvalue())
            temp_files.append(temp_path)
        
        process_files(temp_files, temp_output_dir)

else:  # Folder Path mode
    st.header("Process Folder")
    
    st.info("📌 **How to use:**\n1. Copy your folder path from File Explorer\n2. Paste it below\n3. Click 'Start Processing'")
    
    folder_path = st.text_input(
        "Enter the path to your folder containing images",
        placeholder="e.g., C:\\Users\\Documents\\Payrolls or /home/user/images",
        help="Drag and drop folder path here or type the path directly. Example: C:\\Users\\Administrator\\Desktop\\OCR_Z\\samples",
        key="folder_text_input"
    )

    if folder_path:
        folder_path_obj = Path(folder_path)
        
        if not folder_path_obj.exists():
            st.error(f"❌ Folder not found: {folder_path}")
        elif not folder_path_obj.is_dir():
            st.error(f"❌ Path is not a directory: {folder_path}")
        else:
            # Find all images in the folder
            allowed_exts = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"}
            image_files = [
                f for f in sorted(folder_path_obj.rglob("*"))
                if f.suffix.lower() in allowed_exts and f.is_file()
            ]

            if not image_files:
                st.warning(f"⚠️ No image files found in: {folder_path}")
            else:
                st.info(f"Found {len(image_files)} image file(s) in the folder")
                
                # Show preview of images to be processed
                with st.expander("Preview Images to Process"):
                    cols = st.columns(3)
                    for idx, img_file in enumerate(image_files[:9]):  # Show max 9
                        with cols[idx % 3]:
                            try:
                                img = Image.open(img_file)
                                img.thumbnail((200, 200))
                                st.image(img, caption=img_file.name, use_container_width=True)
                            except Exception as e:
                                st.error(f"Could not load {img_file.name}")
                
                if st.button("🚀 Start Processing Folder", type="primary"):
                    process_files(image_files, folder_path_obj.parent)