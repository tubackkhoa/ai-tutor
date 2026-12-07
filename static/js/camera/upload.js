const ALLOWED_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MAX_IMAGE_BYTES = 4_000_000;

export async function imageFileToAttachment(file) {
  if (!ALLOWED_TYPES.has(file.type)) {
    throw new Error('Chỉ hỗ trợ ảnh JPEG, PNG hoặc WebP.');
  }
  if (file.size > MAX_IMAGE_BYTES) {
    throw new Error('Ảnh vượt quá giới hạn 4 MB.');
  }

  const dataUrl = await readAsDataUrl(file);
  const dimensions = await imageDimensions(dataUrl);
  return {
    id: globalThis.crypto?.randomUUID?.() ||
      `upload-${Date.now()}-${Math.random().toString(16).slice(2)}`,
    mime_type: file.type,
    data: dataUrl.split(',')[1],
    source: 'upload',
    captured_at: Date.now(),
    width: dimensions.width,
    height: dimensions.height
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

function imageDimensions(dataUrl) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () =>
      resolve({ width: image.naturalWidth, height: image.naturalHeight });
    image.onerror = () => reject(new Error('Tệp ảnh không hợp lệ.'));
    image.src = dataUrl;
  });
}

