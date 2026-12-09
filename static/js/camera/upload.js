const ALLOWED_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MAX_IMAGE_BYTES = 4_000_000;
const MAX_SOURCE_IMAGE_BYTES = 20_000_000;
export const IMAGE_MAX_DIMENSION = 1280;
const JPEG_QUALITIES = [0.86, 0.72, 0.6];

export async function imageFileToAttachment(file) {
  if (!ALLOWED_TYPES.has(file.type)) {
    throw new Error('Chỉ hỗ trợ ảnh JPEG, PNG hoặc WebP.');
  }
  if (file.size > MAX_SOURCE_IMAGE_BYTES) {
    throw new Error('Ảnh nguồn vượt quá giới hạn 20 MB.');
  }

  const dataUrl = await readAsDataUrl(file);
  const image = await loadImage(dataUrl);
  const dimensions = fitImageDimensions(
    image.naturalWidth,
    image.naturalHeight
  );
  const encoded = resizeImage(image, dimensions);
  const data = encoded.split(',')[1];
  if (!data || base64Bytes(data) > MAX_IMAGE_BYTES) {
    throw new Error('Không thể nén ảnh xuống dưới giới hạn 4 MB.');
  }
  return {
    id: globalThis.crypto?.randomUUID?.() ||
      `upload-${Date.now()}-${Math.random().toString(16).slice(2)}`,
    mime_type: 'image/jpeg',
    data,
    source: 'upload',
    captured_at: Date.now(),
    width: dimensions.width,
    height: dimensions.height
  };
}

export function fitImageDimensions(
  width,
  height,
  maxDimension = IMAGE_MAX_DIMENSION
) {
  const safeWidth = Math.max(1, Math.round(Number(width) || 1));
  const safeHeight = Math.max(1, Math.round(Number(height) || 1));
  const longestEdge = Math.max(safeWidth, safeHeight);
  const scale = Math.min(1, Math.max(1, maxDimension) / longestEdge);
  return {
    width: Math.max(1, Math.round(safeWidth * scale)),
    height: Math.max(1, Math.round(safeHeight * scale))
  };
}

export function attachmentDataUrl(attachment) {
  return `data:${attachment.mime_type};base64,${attachment.data}`;
}

function readAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('Không đọc được tệp ảnh.'));
    reader.readAsDataURL(file);
  });
}

function loadImage(dataUrl) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error('Tệp ảnh không hợp lệ.'));
    image.src = dataUrl;
  });
}

function resizeImage(image, dimensions) {
  const canvas = document.createElement('canvas');
  canvas.width = dimensions.width;
  canvas.height = dimensions.height;
  const context = canvas.getContext('2d', { alpha: false });
  if (!context) throw new Error('Không thể xử lý ảnh trong trình duyệt.');

  context.fillStyle = '#ffffff';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, 0, 0, canvas.width, canvas.height);

  for (const quality of JPEG_QUALITIES) {
    const encoded = canvas.toDataURL('image/jpeg', quality);
    const base64 = encoded.split(',')[1] || '';
    if (base64Bytes(base64) <= MAX_IMAGE_BYTES) return encoded;
  }
  return canvas.toDataURL(
    'image/jpeg',
    JPEG_QUALITIES[JPEG_QUALITIES.length - 1]
  );
}

function base64Bytes(value) {
  const padding = value.endsWith('==') ? 2 : value.endsWith('=') ? 1 : 0;
  return Math.max(0, Math.floor((value.length * 3) / 4) - padding);
}

