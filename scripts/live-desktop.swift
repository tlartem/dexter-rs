// Native screen capture and input bridge. Left clicks require launch opt-in;
// model action chunks additionally require per-move authorization.
// Direct scrolling is supported; keyboard input requires --allow-keyboard.
// No right-button or held-drag events.
// User-takeover detection runs only while armed (during a task), so a resident
// server survives the user moving the mouse between tasks. Per-task step and
// time limits are enforced by the Rust caller.
// Compile: swiftc -parse-as-library -O scripts/live-desktop.swift -o .native/live-desktop
import AppKit
import ApplicationServices
import CoreImage
import Foundation
import ImageIO
import ScreenCaptureKit

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}
func emit(_ object: [String: Any]) throws {
    let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    FileHandle.standardOutput.write(data + Data([10]))
}
/// JPEG -> binary PPM (RGB) through ImageIO and an sRGB premultipliedLast context.
/// Decode in-process to avoid spawning a helper for each frame.
func decodeToPPM(_ input: URL, _ output: URL) throws {
    func failure(_ message: String) -> NSError { NSError(domain: message, code: 1) }
    guard !FileManager.default.fileExists(atPath: output.path) else { throw failure("Refusing to overwrite RGB output") }
    let size = (try input.resourceValues(forKeys: [.fileSizeKey])).fileSize ?? Int.max
    guard size <= 32 * 1024 * 1024 else { throw failure("Encoded image exceeds 32 MiB") }
    guard let source = CGImageSourceCreateWithURL(input as CFURL, nil),
          let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
          let width = properties[kCGImagePropertyPixelWidth] as? Int,
          let height = properties[kCGImagePropertyPixelHeight] as? Int,
          width > 0 && height > 0 && width <= 4096 && height <= 4096 && width * height <= 8_388_608
    else { throw failure("Unsupported image dimensions") }
    guard let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw failure("ImageIO decoding failed") }
    var rgba = [UInt8](repeating: 0, count: width * height * 4)
    let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    let success = rgba.withUnsafeMutableBytes { bytes -> Bool in
        guard let context = CGContext(data: bytes.baseAddress, width: width, height: height,
            bitsPerComponent: 8, bytesPerRow: width * 4, space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        else { return false }
        context.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        return true
    }
    guard success else { throw failure("RGB conversion failed") }
    let header = Array("P6\n\(width) \(height)\n255\n".utf8)
    var ppm = [UInt8](repeating: 0, count: header.count + width * height * 3)
    ppm.withUnsafeMutableBufferPointer { out in
        rgba.withUnsafeBufferPointer { src in
            for (i, byte) in header.enumerated() { out[i] = byte }
            var o = header.count
            for i in stride(from: 0, to: src.count, by: 4) {
                out[o] = src[i]; out[o + 1] = src[i + 1]; out[o + 2] = src[i + 2]
                o += 3
            }
        }
    }
    try Data(ppm).write(to: output, options: [.withoutOverwriting])
}

/// Decodes up to four [jpeg, ppm] pairs concurrently.
func decodePairs(_ pairs: [[String]]) throws -> [String: Any] {
    guard (1...4).contains(pairs.count), pairs.allSatisfy({ $0.count == 2 }) else {
        throw NSError(domain: "decode expects 1-4 [input, output] pairs", code: 1)
    }
    var errors = [String?](repeating: nil, count: pairs.count)
    let lock = NSLock()
    DispatchQueue.concurrentPerform(iterations: pairs.count) { i in
        do {
            try decodeToPPM(URL(fileURLWithPath: pairs[i][0]), URL(fileURLWithPath: pairs[i][1]))
        } catch {
            lock.lock(); errors[i] = String(describing: error); lock.unlock()
        }
    }
    if let message = errors.compactMap({ $0 }).first { throw NSError(domain: message, code: 1) }
    return ["decoded": pairs.count]
}

/// US-ANSI virtual key codes for key combinations. Text uses Unicode events instead.
let namedKeys: [String: CGKeyCode] = [
    "enter": 36, "return": 36, "tab": 48, "space": 49, "backspace": 51, "delete": 51,
    "forward_delete": 117, "esc": 53, "escape": 53, "left": 123, "right": 124, "down": 125, "up": 126,
    "home": 115, "end": 119, "page_up": 116, "page_down": 121,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100,
    "f9": 101, "f10": 109, "f11": 103, "f12": 111,
]
let characterKeys: [Character: CGKeyCode] = [
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12,
    "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23,
    "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34,
    "p": 35, "l": 37, "j": 38, "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46,
    ".": 47, "`": 50,
]
let modifierKeys: [String: (CGKeyCode, CGEventFlags)] = [
    "cmd": (55, .maskCommand), "command": (55, .maskCommand), "shift": (56, .maskShift),
    "alt": (58, .maskAlternate), "option": (58, .maskAlternate), "ctrl": (59, .maskControl),
    "control": (59, .maskControl), "fn": (63, .maskSecondaryFn),
]

struct Sample {
    let id: Int
    let time: Double
    let state: [Double]
    let jpeg: Data
}
final class Capture: NSObject, SCStreamOutput, SCStreamDelegate {
    let queue = DispatchQueue(label: "dexter.live.capture")
    let context = CIContext(options: [.cacheIntermediates: false])
    let display = CGMainDisplayID()
    let bounds = CGDisplayBounds(CGMainDisplayID())
    let started = ProcessInfo.processInfo.systemUptime
    var stream: SCStream?
    var samples = [Sample]()
    var nextID = 0
    var error: String?
    var expected = CGEvent(source: nil)?.location ?? .zero
    var previousExpected = CGEvent(source: nil)?.location ?? .zero
    var settlingUntil = 0.0
    var allowLeftClicks = false
    var allowKeyboard = false
    var armed = false
    var ownLeftDown = false
    var buttonEvents = 0
    /// Capture time of the newest frame whose content changed (used by `settle`).
    var lastContent = 0.0

    func now() -> Double { ProcessInfo.processInfo.systemUptime - started }

    func start() async throws {
        guard CGPreflightScreenCaptureAccess(), CGPreflightPostEventAccess() else {
            fail("Screen capture and event-posting permissions are required")
        }
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        guard let screen = content.displays.first(where: { $0.displayID == display }) else {
            fail("Main display is not available")
        }
        let config = SCStreamConfiguration()
        config.width = Int(bounds.width)
        config.height = Int(bounds.height)
        config.minimumFrameInterval = CMTime(value: 1, timescale: 30)
        config.pixelFormat = kCVPixelFormatType_32BGRA
        config.queueDepth = 3
        config.showsCursor = true
        let stream = SCStream(filter: SCContentFilter(display: screen, excludingApplications: [], exceptingWindows: []),
                              configuration: config, delegate: self)
        self.stream = stream
        try stream.addStreamOutput(self, type: .screen, sampleHandlerQueue: queue)
        try await stream.startCapture()
    }
    func near(_ a: CGPoint, _ b: CGPoint) -> Bool {
        hypot(a.x - b.x, a.y - b.y) <= 4
    }
    func checkUser() {
        if CGMainDisplayID() != display || CGDisplayBounds(display) != bounds {
            error = "Display changed"; return
        }
        guard let point = CGEvent(source: nil)?.location else { error = "Cursor unavailable"; return }
        guard armed else { expected = point; previousExpected = point; return }
        let now = ProcessInfo.processInfo.systemUptime
        if !near(point, expected) && !(now <= settlingUntil && near(point, previousExpected)) {
            error = "User moved the mouse; stopping"
        }
        if (CGEventSource.buttonState(.combinedSessionState, button: .left) && !ownLeftDown)
            || CGEventSource.buttonState(.combinedSessionState, button: .right) {
            error = "User held a mouse button; stopping"
        }
    }
    var streamFailure: String?
    func stream(_ stream: SCStream, didStopWithError error: Error) {
        queue.async { self.streamFailure = error.localizedDescription; self.error = error.localizedDescription }
    }
    /// Starts takeover detection from the current cursor position.
    func arm() throws -> [String: Any] {
        try queue.sync {
            if let failure = streamFailure { throw NSError(domain: failure, code: 1) }
            let point = CGEvent(source: nil)?.location ?? .zero
            expected = point; previousExpected = point; settlingUntil = 0
            error = nil
            armed = true
            return ["armed": true, "allow_left_clicks": allowLeftClicks]
        }
    }
    func disarm() -> [String: Any] {
        releaseLeft()
        queue.sync { armed = false; if streamFailure == nil { error = nil } }
        return ["armed": false]
    }
    func stream(_ stream: SCStream, didOutputSampleBuffer buffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen, error == nil else { return }
        let attachments = CMSampleBufferGetSampleAttachmentsArray(buffer, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]]
        let status = (attachments?.first?[.status] as? Int).flatMap(SCFrameStatus.init(rawValue:))
        if status == nil || status == .complete { lastContent = now() }
        checkUser()
        guard error == nil, let pixelBuffer = CMSampleBufferGetImageBuffer(buffer),
              let point = CGEvent(source: nil)?.location else { return }
        let image = CIImage(cvPixelBuffer: pixelBuffer)
        guard let cgImage = context.createCGImage(image, from: image.extent) else { error = "Image conversion failed"; return }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, "public.jpeg" as CFString, 1, nil) else {
            error = "JPEG encoder unavailable"; return
        }
        CGImageDestinationAddImage(dest, cgImage, [kCGImageDestinationLossyCompressionQuality: 0.5] as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { error = "JPEG encoding failed"; return }
        let t = ProcessInfo.processInfo.systemUptime - started
        let row: [Double] = [Double((point.x - bounds.minX) / bounds.width), Double((point.y - bounds.minY) / bounds.height),
            CGEventSource.buttonState(.combinedSessionState, button: .left) ? 1 : 0,
            CGEventSource.buttonState(.combinedSessionState, button: .right) ? 1 : 0, 0]
        samples.append(Sample(id: nextID, time: t, state: row, jpeg: data as Data))
        nextID += 1
        if samples.count > 360 { samples.removeFirst() }
    }
    func snapshot(_ path: String, after: Double?) throws -> [String: Any] {
        if let after = after {
            let deadline = ProcessInfo.processInfo.systemUptime + 3
            while queue.sync(execute: { (samples.last?.time ?? -1) <= after && error == nil }) {
                guard ProcessInfo.processInfo.systemUptime < deadline else {
                    throw NSError(domain: "No fresh frame after movement", code: 1)
                }
                Thread.sleep(forTimeInterval: 0.01)
            }
        }
        return try queue.sync {
            checkUser()
            if let error = error { throw NSError(domain: error, code: 1) }
            guard samples.count >= 8, let latest = samples.last else {
                throw NSError(domain: "Not enough captured frames", code: 1)
            }
            let directory = URL(fileURLWithPath: path, isDirectory: true)
            guard !FileManager.default.fileExists(atPath: path) else {
                throw NSError(domain: "Refusing snapshot overwrite", code: 1)
            }
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
            var rows = [[String: Any]]()
            // Preserve all state rows; only recent images are needed by upstream's 200 ms selector.
            for sample in samples {
                var row: [String: Any] = ["id": sample.id, "t": sample.time, "state": sample.state]
                if latest.time - sample.time <= 1.0 {
                    let name = String(format: "frame-%06d.jpg", sample.id)
                    try sample.jpeg.write(to: directory.appendingPathComponent(name), options: [.withoutOverwriting])
                    row["jpeg"] = name
                }
                rows.append(row)
            }
            let result: [String: Any] = ["directory": directory.path, "samples": rows,
                "size": [Int(bounds.width), Int(bounds.height)], "cursor": latest.state.prefix(2).map { $0 },
                "newest_id": latest.id, "newest_t": latest.time]
            let metadata = try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
            try metadata.write(to: directory.appendingPathComponent("snapshot.json"), options: [.withoutOverwriting])
            return result
        }
    }
    func releaseLeft() {
        queue.sync {
            if ownLeftDown {
                let point = CGEvent(source: nil)?.location ?? expected
                let event = CGEvent(mouseEventSource: nil, mouseType: .leftMouseUp, mouseCursorPosition: point, mouseButton: .left)
                event?.post(tap: .cghidEventTap)
                buttonEvents += 1
                ownLeftDown = false
            }
        }
    }
    /// Agent-directed input (not model output). Coordinates are frame pixels,
    /// which equal screen points because capture runs at logical resolution.
    func point(_ x: Double, _ y: Double) throws -> CGPoint {
        guard x.isFinite, y.isFinite, x >= 0, y >= 0, x < bounds.width, y < bounds.height else {
            throw NSError(domain: "Point outside the captured screen", code: 1)
        }
        return CGPoint(x: bounds.minX + x, y: bounds.minY + y)
    }
    func post(_ event: CGEvent?) throws {
        guard let event = event else { throw NSError(domain: "Could not construct event", code: 1) }
        event.post(tap: .cghidEventTap)
    }
    func click(x: Double, y: Double, count: Int) throws -> [String: Any] {
        guard allowLeftClicks else { throw NSError(domain: "Clicks are disabled for this bridge", code: 1) }
        guard (1...3).contains(count) else { throw NSError(domain: "click count must be 1-3", code: 1) }
        let target = try point(x, y)
        try post(CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: target, mouseButton: .left))
        Thread.sleep(forTimeInterval: 0.05)
        for n in 1...count {
            for type in [CGEventType.leftMouseDown, .leftMouseUp] {
                let event = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: target, mouseButton: .left)
                event?.setIntegerValueField(.mouseEventClickState, value: Int64(n))
                try post(event)
            }
            Thread.sleep(forTimeInterval: 0.03)
        }
        return ["clicked": count, "x": x, "y": y]
    }
    func scroll(x: Double, y: Double, dx: Int32, dy: Int32) throws -> [String: Any] {
        guard abs(dx) <= 50, abs(dy) <= 50 else { throw NSError(domain: "scroll is limited to 50 lines", code: 1) }
        let target = try point(x, y)
        try post(CGEvent(mouseEventSource: nil, mouseType: .mouseMoved, mouseCursorPosition: target, mouseButton: .left))
        Thread.sleep(forTimeInterval: 0.05)
        try post(CGEvent(scrollWheelEvent2Source: nil, units: .line, wheelCount: 2, wheel1: dy, wheel2: dx, wheel3: 0))
        return ["scrolled": [dx, dy]]
    }
    func typeText(_ text: String) throws -> [String: Any] {
        guard allowKeyboard else { throw NSError(domain: "Keyboard input is disabled for this bridge", code: 1) }
        guard text.utf16.count <= 4096 else { throw NSError(domain: "text exceeds 4096 UTF-16 units", code: 1) }
        let units = Array(text.utf16)
        var index = 0
        while index < units.count {
            let chunk = Array(units[index..<min(index + 16, units.count)])
            for down in [true, false] {
                let event = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: down)
                chunk.withUnsafeBufferPointer { event?.keyboardSetUnicodeString(stringLength: chunk.count, unicodeString: $0.baseAddress) }
                try post(event)
            }
            index += chunk.count
            Thread.sleep(forTimeInterval: 0.01)
        }
        return ["typed": text.count]
    }
    func pressKeys(_ keys: [String]) throws -> [String: Any] {
        guard allowKeyboard else { throw NSError(domain: "Keyboard input is disabled for this bridge", code: 1) }
        guard (1...5).contains(keys.count) else { throw NSError(domain: "1-5 keys", code: 1) }
        var flags = CGEventFlags()
        var modifiers = [CGKeyCode]()
        var main: CGKeyCode?
        for raw in keys {
            let key = raw.lowercased()
            if let (code, flag) = modifierKeys[key] {
                modifiers.append(code); flags.insert(flag)
            } else if main == nil, let code = namedKeys[key] ?? (key.count == 1 ? characterKeys[key.first!] : nil) {
                main = code
            } else {
                throw NSError(domain: "Unsupported or repeated key: \(raw)", code: 1)
            }
        }
        var active = CGEventFlags()
        for (code, key) in zip(modifiers, keys.compactMap { modifierKeys[$0.lowercased()]?.1 }) {
            active.insert(key)
            let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: true)
            event?.flags = active
            try post(event)
        }
        if let main = main {
            for down in [true, false] {
                let event = CGEvent(keyboardEventSource: nil, virtualKey: main, keyDown: down)
                event?.flags = flags
                try post(event)
            }
        }
        for code in modifiers.reversed() {
            let event = CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: false)
            try post(event)
        }
        return ["pressed": keys]
    }
    /// Waits until no frame with new content arrived for `quiet` seconds, or `timeout`.
    func settle(quiet: Double, timeout: Double) throws -> [String: Any] {
        let start = now()
        Thread.sleep(forTimeInterval: 0.05)
        while true {
            let (last, failure) = queue.sync { (lastContent, error) }
            if let failure = failure { throw NSError(domain: failure, code: 1) }
            let t = now()
            if t - last >= quiet || t - start >= timeout {
                return ["settled": t - last >= quiet, "seconds": t - start]
            }
            Thread.sleep(forTimeInterval: 0.02)
        }
    }
    /// Writes the newest frame as JPEG, optionally cropped (screen pixels) and
    /// with a marker drawn at `mark` (screen pixels).
    func frame(_ path: String, crop: [Double]?, mark: [Double]?) throws -> [String: Any] {
        let jpeg: Data = try queue.sync {
            if let error = error { throw NSError(domain: error, code: 1) }
            guard let latest = samples.last else { throw NSError(domain: "No captured frame yet", code: 1) }
            return latest.jpeg
        }
        let url = URL(fileURLWithPath: path)
        let size = [Int(bounds.width), Int(bounds.height)]
        guard crop != nil || mark != nil else {
            try jpeg.write(to: url, options: [.withoutOverwriting])
            return ["path": path, "size": size, "region": [0, 0, size[0], size[1]]]
        }
        guard let source = CGImageSourceCreateWithData(jpeg as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw NSError(domain: "Frame decoding failed", code: 1)
        }
        let scale = Double(image.width) / Double(bounds.width)
        var region = CGRect(x: 0, y: 0, width: bounds.width, height: bounds.height)
        if let crop = crop {
            guard crop.count == 4, crop.allSatisfy({ $0.isFinite }), crop[2] >= 8, crop[3] >= 8 else {
                throw NSError(domain: "crop must be [x, y, width, height] with width/height >= 8", code: 1)
            }
            region = CGRect(x: crop[0], y: crop[1], width: crop[2], height: crop[3]).integral.intersection(region)
            guard !region.isNull, region.width >= 8, region.height >= 8 else {
                throw NSError(domain: "crop is outside the screen", code: 1)
            }
        }
        let pixels = CGRect(x: region.minX * scale, y: region.minY * scale,
                            width: region.width * scale, height: region.height * scale).integral
        guard let cropped = image.cropping(to: pixels),
              let context = CGContext(data: nil, width: cropped.width, height: cropped.height, bitsPerComponent: 8,
                                      bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
            throw NSError(domain: "Frame crop failed", code: 1)
        }
        let height = Double(cropped.height)
        context.draw(cropped, in: CGRect(x: 0, y: 0, width: cropped.width, height: cropped.height))
        if let mark = mark, mark.count == 2 {
            // CoreGraphics has a bottom-left origin; screen pixels are top-left.
            let x = (mark[0] - region.minX) * scale, y = height - (mark[1] - region.minY) * scale
            let r = 12 * scale
            context.setLineWidth(2 * scale)
            for (color, inset) in [(CGColor(red: 1, green: 1, blue: 1, alpha: 1), -1.5 * scale),
                                   (CGColor(red: 1, green: 0, blue: 0.2, alpha: 1), 0)] {
                context.setStrokeColor(color)
                let radius = r - inset
                context.strokeEllipse(in: CGRect(x: x - radius, y: y - radius, width: 2 * radius, height: 2 * radius))
                context.strokeLineSegments(between: [CGPoint(x: x - 2 * radius, y: y), CGPoint(x: x - radius / 2, y: y),
                    CGPoint(x: x + radius / 2, y: y), CGPoint(x: x + 2 * radius, y: y),
                    CGPoint(x: x, y: y - 2 * radius), CGPoint(x: x, y: y - radius / 2),
                    CGPoint(x: x, y: y + radius / 2), CGPoint(x: x, y: y + 2 * radius)])
            }
        }
        guard let output = context.makeImage(),
              let destination = CGImageDestinationCreateWithURL(url as CFURL, "public.jpeg" as CFString, 1, nil) else {
            throw NSError(domain: "JPEG encoder unavailable", code: 1)
        }
        guard !FileManager.default.fileExists(atPath: path) else { throw NSError(domain: "Refusing frame overwrite", code: 1) }
        CGImageDestinationAddImage(destination, output, [kCGImageDestinationLossyCompressionQuality: 0.8] as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { throw NSError(domain: "JPEG encoding failed", code: 1) }
        return ["path": path, "size": size,
                "region": [Int(region.minX), Int(region.minY), Int(region.width), Int(region.height)]]
    }
    /// Actionable Accessibility elements of the frontmost app's focused window,
    /// in screen pixels. Read-only; bounded by node count and time.
    func elements(includeText: Bool) -> [String: Any] {
        guard AXIsProcessTrusted() else { return ["unavailable": "Accessibility permission is required"] }
        guard let app = NSWorkspace.shared.frontmostApplication else { return ["unavailable": "No frontmost application"] }
        let root = AXUIElementCreateApplication(app.processIdentifier)
        AXUIElementSetMessagingTimeout(root, 0.5)
        func attribute(_ element: AXUIElement, _ name: String) -> AnyObject? {
            var value: AnyObject?
            return AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success ? value : nil
        }
        func string(_ element: AXUIElement, _ name: String) -> String? {
            guard let text = attribute(element, name) as? String else { return nil }
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            return trimmed.isEmpty ? nil : String(trimmed.prefix(80))
        }
        func geometry(_ element: AXUIElement) -> CGRect? {
            var origin = CGPoint.zero, size = CGSize.zero
            guard let p = attribute(element, kAXPositionAttribute), CFGetTypeID(p) == AXValueGetTypeID(),
                  let s = attribute(element, kAXSizeAttribute), CFGetTypeID(s) == AXValueGetTypeID(),
                  AXValueGetValue(p as! AXValue, .cgPoint, &origin), AXValueGetValue(s as! AXValue, .cgSize, &size)
            else { return nil }
            return CGRect(origin: origin, size: size)
        }
        var roles: Set<String> = ["AXButton", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton",
            "AXComboBox", "AXTextField", "AXTextArea", "AXLink", "AXMenuItem", "AXSlider", "AXDisclosureTriangle",
            "AXSwitch", "AXIncrementor", "AXColorWell"]
        if includeText { roles.formUnion(["AXStaticText", "AXImage", "AXHeading"]) }
        let window = attribute(root, kAXFocusedWindowAttribute).map { $0 as! AXUIElement }
        var pending: [(AXUIElement, Int)] = [(window ?? root, 0)]
        var found = [[String: Any]]()
        var visited = 0
        let deadline = ProcessInfo.processInfo.systemUptime + 1.5
        var truncated = false
        while !pending.isEmpty {
            if visited >= 4000 || found.count >= 400 || ProcessInfo.processInfo.systemUptime > deadline {
                truncated = true; break
            }
            let (element, depth) = pending.removeFirst()
            visited += 1
            let role = string(element, kAXRoleAttribute) ?? ""
            if roles.contains(role), let frame = geometry(element), frame.width >= 2, frame.height >= 2 {
                let visible = frame.intersection(bounds)
                if !visible.isNull, visible.width >= 2, visible.height >= 2 {
                    var item: [String: Any] = ["role": String(role.dropFirst(2)).lowercased(),
                        "x": Int((visible.midX - bounds.minX).rounded()), "y": Int((visible.midY - bounds.minY).rounded())]
                    let label = string(element, kAXTitleAttribute) ?? string(element, kAXDescriptionAttribute)
                        ?? string(element, "AXPlaceholderValue") ?? string(element, kAXHelpAttribute)
                    if let label = label { item["label"] = label }
                    if let value = string(element, kAXValueAttribute), value != label { item["value"] = value }
                    if (attribute(element, kAXEnabledAttribute) as? Bool) == false { item["disabled"] = true }
                    if (attribute(element, kAXFocusedAttribute) as? Bool) == true { item["focused"] = true }
                    if label != nil || item["value"] != nil || role != "AXImage" { found.append(item) }
                }
            }
            if depth < 60, let children = attribute(element, kAXChildrenAttribute) as? [AXUIElement] {
                pending.append(contentsOf: children.map { ($0, depth + 1) })
            }
        }
        var result: [String: Any] = ["app": app.localizedName ?? "", "elements": found, "truncated": truncated,
                                     "size": [Int(bounds.width), Int(bounds.height)]]
        if let window = window, let title = string(window, kAXTitleAttribute) { result["window"] = title }
        return result
    }
    func move(_ rows: [[Double]], confirmation: String) throws -> [String: Any] {
        let clicksAuthorized = allowLeftClicks && confirmation == "authorized-left-clicks"
        guard armed, clicksAuthorized || confirmation == "authorized-moves-only", rows.count == 4,
              rows.allSatisfy({ $0.count == 5 && $0.allSatisfy({ $0.isFinite }) && $0[0] >= 0 && $0[0] < 1
                  && $0[1] >= 0 && $0[1] < 1 && ($0[2] == 0 || (clicksAuthorized && $0[2] == 1))
                  && $0[3] == 0 && $0[4] == 0 }) else {
            throw NSError(domain: "Refusing unauthorized or invalid actions", code: 1)
        }
        if rows.contains(where: { $0[2] != 0 }) {
            guard rows.last![2] == 0, rows.allSatisfy({ $0[0] == rows[0][0] && $0[1] == rows[0][1] }) else {
                throw NSError(domain: "Refusing held button or drag", code: 1)
            }
        }
        let before = buttonEvents
        defer { releaseLeft() }
        var clickCount = 0
        for row in rows {
            try queue.sync {
                checkUser()
                if let error = error { throw NSError(domain: error, code: 1) }
                let point = CGPoint(x: bounds.minX + row[0] * bounds.width, y: bounds.minY + row[1] * bounds.height)
                guard let event = CGEvent(mouseEventSource: nil, mouseType: .mouseMoved,
                                          mouseCursorPosition: point, mouseButton: .left) else {
                    throw NSError(domain: "Could not construct movement event", code: 1)
                }
                previousExpected = expected
                expected = point
                settlingUntil = ProcessInfo.processInfo.systemUptime + 0.1
                event.post(tap: .cghidEventTap)
                let left = row[2] == 1
                if left != ownLeftDown {
                    if left { clickCount += 1 }
                    guard let button = CGEvent(mouseEventSource: nil,
                        mouseType: left ? .leftMouseDown : .leftMouseUp,
                        mouseCursorPosition: point, mouseButton: .left) else {
                        throw NSError(domain: "Could not construct button event", code: 1)
                    }
                    button.setIntegerValueField(.mouseEventClickState, value: Int64(max(1, clickCount)))
                    ownLeftDown = left
                    button.post(tap: .cghidEventTap)
                    buttonEvents += 1
                }
            }
            Thread.sleep(forTimeInterval: 1.0 / 30.0)
        }
        return ["button_events": buttonEvents - before, "cursor": Array(rows.last!.prefix(2)), 
                "moved_t": ProcessInfo.processInfo.systemUptime - started]
    }
}

/// One bridge command. Errors are reported to the caller; the bridge keeps running.
func handle(_ capture: Capture, _ command: String, _ request: [String: Any]) throws -> [String: Any] {
    if command == "snapshot", let path = request["directory"] as? String {
        return try capture.snapshot(path, after: request["after_t"] as? Double)
    } else if command == "click", let x = request["x"] as? Double, let y = request["y"] as? Double {
        return try capture.click(x: x, y: y, count: request["count"] as? Int ?? 1)
    } else if command == "scroll", let x = request["x"] as? Double, let y = request["y"] as? Double {
        return try capture.scroll(x: x, y: y, dx: Int32(request["dx"] as? Int ?? 0), dy: Int32(request["dy"] as? Int ?? 0))
    } else if command == "type", let text = request["text"] as? String {
        return try capture.typeText(text)
    } else if command == "key", let keys = request["keys"] as? [String] {
        return try capture.pressKeys(keys)
    } else if command == "frame", let path = request["path"] as? String {
        return try capture.frame(path, crop: request["crop"] as? [Double], mark: request["mark"] as? [Double])
    } else if command == "settle" {
        return try capture.settle(quiet: request["quiet"] as? Double ?? 0.25,
                                timeout: min(request["timeout"] as? Double ?? 2, 5))
    } else if command == "elements" {
        return capture.elements(includeText: request["text"] as? Bool ?? false)
    } else if command == "arm" {
        return try capture.arm()
    } else if command == "disarm" {
        return capture.disarm()
    } else if command == "decode", let pairs = request["pairs"] as? [[String]] {
        return try decodePairs(pairs)
    } else if command == "move", let rows = request["actions"] as? [[Double]],
              let confirmation = request["confirmation"] as? String {
        return try capture.move(rows, confirmation: confirmation)
    }
    throw NSError(domain: "Unknown command or arguments; no events posted", code: 1)
}

@main struct Main {
    static func main() async {
        let arguments = Array(CommandLine.arguments.dropFirst())
        let modes = Set(["--confirm-live-moves-only", "--confirm-live-left-clicks"])
        guard let mode = arguments.first, modes.contains(mode),
              arguments.dropFirst().allSatisfy({ $0 == "--allow-keyboard" }), arguments.count <= 2 else {
            fail("Usage: live-desktop --confirm-live-moves-only | --confirm-live-left-clicks [--allow-keyboard]")
        }
        let capture = Capture()
        capture.allowLeftClicks = mode == "--confirm-live-left-clicks"
        capture.allowKeyboard = arguments.contains("--allow-keyboard")
        do {
            try await capture.start()
            try emit(["ready": true, "size": [Int(capture.bounds.width), Int(capture.bounds.height)]])
            while let line = readLine() {
                guard let data = line.data(using: .utf8),
                      let request = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let command = request["command"] as? String else { fail("Invalid command") }
                if command == "stop" { break }
                do {
                    try emit(handle(capture, command, request))
                } catch {
                    capture.releaseLeft()
                    try emit(["error": (error as NSError).domain])
                }
            }
            capture.releaseLeft()
            try await capture.stream?.stopCapture()
        } catch {
            capture.releaseLeft()
            fail(String(describing: error))
        }
    }
}
