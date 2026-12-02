function loadImage(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Could not open that photo."));
    };
    img.src = url;
  });
}

export async function prepare(file, maxSide = 1600, quality = 0.9) {
  let source, w, h;
  try {
    source = await createImageBitmap(file, { imageOrientation: "from-image" });
    w = source.width;
    h = source.height;
  } catch {
    source = await loadImage(file); // browsers rotate <img> by the photo's EXIF data
    w = source.naturalWidth;
    h = source.naturalHeight;
  }
  const scale = Math.min(1, maxSide / Math.max(w, h));
  const width = Math.round(w * scale);
  const height = Math.round(h * scale);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").drawImage(source, 0, 0, width, height);
  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
  if (!blob) throw new Error("Could not process that photo.");
  return { blob, url: URL.createObjectURL(blob), width, height };
}
