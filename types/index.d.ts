/**
 * Configuration options for the face detection algorithm.
 */
export interface PicoFaceOptions {
  /** Step size for moving the detection window, as a fraction of its current size; must be > 0 (default: 0.1). */
  shiftfactor?: number;
  /** Factor by which the detection window shrinks at each scale level; must be > 1 (default: 1.1). */
  scalefactor?: number;
  /** Minimum face size as a fraction of sqrt(width * height) of the image (default: 0.1). */
  initialsize?: number;
  /** Overlap ratio (intersection over the smaller detection's area) above which detections are merged (default: 0.2). */
  threshold?: number;
  /** Number of frames whose detections are merged to smooth results; integer >= 1 (default: 1). */
  memory?: number;
  /** Rotation angles in degrees to test; rounded and normalized to [0, 360) (default: [0]). */
  rotation?: number[];
}

/**
 * Represents a single face detection result.
 */
export interface PicoFaceDetection {
  /** Row (Y) coordinate of the detection center. */
  r: number;
  /** Column (X) coordinate of the detection center. */
  c: number;
  /** Size of the detected face. */
  s: number;
  /** Quality score: the sum of the scores of all merged detections (higher is better). */
  q: number;
  /** Rotation angle in degrees, in [0, 360), at which the best detection was found. */
  a: number;
}

/**
 * An asynchronous face detector backed by a Web Worker.
 */
export interface PicoFaceDetector {
  /**
   * Detects faces in the image. Calls can overlap; results are returned in call order.
   * The promise rejects if detection fails or the detector has been terminated.
   */
  (image: ImageData): Promise<PicoFaceDetection[]>;
  /** Stops the worker, releases its resources and rejects pending detections. */
  terminate(): void;
}

/**
 * Creates a face detector function using the provided classification cascade and options.
 *
 * @param cascade The classification cascade (e.g. the ArrayBuffer of `classifier.dat`).
 * @param options Optional algorithm configuration.
 * @returns A detector function that takes an ImageData object and returns a Promise resolving to an array of PicoFaceDetection objects.
 * @throws {RangeError} If an option is out of range.
 *
 * @example
 * ```javascript
 * const detector = PicoFace(cascade, { rotation: [0, 30, 330] });
 * const detections = await detector(imageData);
 * detector.terminate();
 * ```
 */
export default function PicoFace(
  cascade: ArrayBuffer | ArrayLike<number>,
  options?: PicoFaceOptions,
): PicoFaceDetector;
