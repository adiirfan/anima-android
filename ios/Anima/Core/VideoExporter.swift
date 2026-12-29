import AVFoundation
import CoreVideo
import Foundation

/// Streams raw RGB float32 frames (`gpu_rgb.f32`) straight into an H.264 MP4 via `AVAssetWriter`
/// so exporting 49-frame 768×768 Wan clips never holds the whole clip in RAM.
public enum VideoExporter {
    public static func exportMP4(
        rgbFloatFile: URL,
        frameCount: Int,
        width: Int,
        height: Int,
        fps: Int32 = 16,
        outputURL: URL
    ) async throws {
        let fm = FileManager.default
        try? fm.removeItem(at: outputURL)

        let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: 8_000_000,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            ],
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = false

        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: attrs)
        guard writer.canAdd(input) else {
            throw NSError(domain: "AnimaVideo", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot add video writer input"])
        }
        writer.add(input)
        guard writer.startWriting() else {
            throw writer.error ?? NSError(domain: "AnimaVideo", code: 2, userInfo: [NSLocalizedDescriptionKey: "Cannot start MP4 writer"])
        }
        writer.startSession(atSourceTime: .zero)

        let fh = try FileHandle(forReadingFrom: rgbFloatFile)
        defer { try? fh.close() }

        let pixels = width * height
        let frameBytes = pixels * 3 * MemoryLayout<Float>.size
        guard let pool = adaptor.pixelBufferPool else {
            throw NSError(domain: "AnimaVideo", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing CVPixelBufferPool"])
        }

        for f in 0..<frameCount {
            while !input.isReadyForMoreMediaData {
                try await Task.sleep(for: .milliseconds(5))
            }
            guard let data = try fh.read(upToCount: frameBytes), data.count == frameBytes else {
                throw NSError(domain: "AnimaVideo", code: 4, userInfo: [NSLocalizedDescriptionKey: "Clip decoder output ended early at frame \(f)"])
            }
            var pbOpt: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOpt)
            guard let pb = pbOpt else {
                throw NSError(domain: "AnimaVideo", code: 5, userInfo: [NSLocalizedDescriptionKey: "Failed allocating CVPixelBuffer"])
            }
            CVPixelBufferLockBaseAddress(pb, [])
            if let base = CVPixelBufferGetBaseAddress(pb) {
                let dstStride = CVPixelBufferGetBytesPerRow(pb)
                let dstPtr = base.assumingMemoryBound(to: UInt8.self)
                data.withUnsafeBytes { raw in
                    let src = raw.bindMemory(to: Float.self)
                    for y in 0..<height {
                        let row = dstPtr + y * dstStride
                        let srcRow = y * width * 3
                        for x in 0..<width {
                            let o = srcRow + x * 3
                            let r = UInt8(min(max(src[o], 0), 1) * 255 + 0.5)
                            let g = UInt8(min(max(src[o + 1], 0), 1) * 255 + 0.5)
                            let b = UInt8(min(max(src[o + 2], 0), 1) * 255 + 0.5)
                            row[x * 4] = b
                            row[x * 4 + 1] = g
                            row[x * 4 + 2] = r
                            row[x * 4 + 3] = 255
                        }
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, [])
            let pts = CMTime(value: CMTimeValue(f), timescale: fps)
            if !adaptor.append(pb, withPresentationTime: pts) {
                throw writer.error ?? NSError(domain: "AnimaVideo", code: 6, userInfo: [NSLocalizedDescriptionKey: "Failed appending video frame \(f)"])
            }
        }

        input.markAsFinished()
        await writer.finishWriting()
        if writer.status != .completed {
            throw writer.error ?? NSError(domain: "AnimaVideo", code: 7, userInfo: [NSLocalizedDescriptionKey: "MP4 export failed"])
        }
    }
}
