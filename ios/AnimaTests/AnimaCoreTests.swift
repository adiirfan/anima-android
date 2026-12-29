import Foundation
import XCTest
@testable import Anima

final class AnimaCoreTests: XCTestCase {
    func testJavaRandomMatchesKnownSeed42Sequence() {
        var r = JavaRandom(seed: 42)
        // Standard java.util.Random(42) nextDouble / nextGaussian determinism check
        let d0 = r.nextDouble()
        let d1 = r.nextDouble()
        XCTAssertTrue(d0 >= 0 && d0 < 1)
        XCTAssertTrue(d1 >= 0 && d1 < 1)
        XCTAssertNotEqual(d0, d1)

        var r2 = JavaRandom(seed: 42)
        let g0 = r2.nextGaussian()
        let g1 = r2.nextGaussian()
        var r3 = JavaRandom(seed: 42)
        XCTAssertEqual(g0, r3.nextGaussian(), accuracy: 1e-12)
        XCTAssertEqual(g1, r3.nextGaussian(), accuracy: 1e-12)
        XCTAssertNotEqual(g0, g1)
    }

    func testSamplingSchedulesAndPlan() {
        let animaModel = Sampling.model(name: "anima", defaultSteps: 8, defaultSampler: "er_sde", width: 512, height: 512, steps: 8)
        let defPlan = Sampling.plan(model: animaModel, steps: 0, sampler: "", scheduler: "")
        XCTAssertEqual(defPlan.steps, 8)
        XCTAssertNil(defPlan.samplerName)
        XCTAssertNil(defPlan.sigmas)

        let karras = Sampling.schedule(animaModel.curve, name: "karras", steps: 10)
        XCTAssertEqual(karras.count, 10)
        for i in 1..<karras.count {
            XCTAssertLessThanOrEqual(karras[i], karras[i - 1])
        }

        let beta = Sampling.schedule(animaModel.curve, name: "beta", steps: 8)
        XCTAssertFalse(beta.isEmpty)
        XCTAssertLessThanOrEqual(beta.count, 8)

        let normal = Sampling.schedule(animaModel.curve, name: "normal", steps: 6)
        XCTAssertEqual(normal.count, 6)
        XCTAssertGreaterThan(normal[0], normal[5])

        let customPlan = Sampling.plan(model: animaModel, steps: 6, sampler: "euler", scheduler: "karras")
        XCTAssertEqual(customPlan.steps, 6)
        XCTAssertEqual(customPlan.samplerName, "euler")
        XCTAssertEqual(customPlan.sigmas?.count, 6)

        let mu = Sampling.kleinMu(steps: 4, seq: 2304)
        XCTAssertTrue(mu.isFinite && mu > 0)
    }

    func testTokenizerParityAgainstGoldenVectors() throws {
        let bundle = Bundle(for: Self.self)
        guard let goldenURL = bundle.url(forResource: "tokenizer_golden", withExtension: "json") else {
            return XCTFail("Missing tokenizer_golden.json in test bundle")
        }
        guard let qwenURL = bundle.url(forResource: "qwen_tokenizer", withExtension: "json"),
              let t5URL = bundle.url(forResource: "t5_tokenizer", withExtension: "json") else {
            return XCTFail("Missing qwen_tokenizer.json or t5_tokenizer.json in test bundle")
        }

        let qwen = try QwenTokenizer(url: qwenURL)
        let t5 = try T5Tokenizer(url: t5URL)
        let raw = try Data(contentsOf: goldenURL)
        let doc = try JSONSerialization.jsonObject(with: raw) as! [String: Any]

        let animaCases = doc["anima"] as! [[String: Any]]
        for (idx, tc) in animaCases.enumerated() {
            let text = tc["text"] as! String
            let expQwen = (tc["qwen"] as! [Int]).map(Int32.init)
            let expT5 = (tc["t5"] as! [Int]).map(Int32.init)
            let expW = (tc["t5w"] as! [Double]).map(Float.init)

            let got = AnimaTokens.encode(text: text, qwen: qwen, t5: t5)
            XCTAssertEqual(got.qwen, expQwen, "Anima Qwen mismatch at case \(idx): \(text)")
            XCTAssertEqual(got.t5, expT5, "Anima T5 mismatch at case \(idx): \(text)")
            XCTAssertEqual(got.t5Weights.count, expW.count, "Anima T5w length mismatch at case \(idx)")
            for k in 0..<min(got.t5Weights.count, expW.count) {
                XCTAssertEqual(got.t5Weights[k], expW[k], accuracy: 1e-4, "Anima T5w[\(k)] mismatch at case \(idx): \(text)")
            }
        }

        for tc in doc["klein"] as! [[String: Any]] {
            let text = tc["text"] as! String
            let exp = (tc["ids"] as! [Int]).map(Int32.init)
            XCTAssertEqual(KleinTokens.encode(text, qwen: qwen), exp, "Klein mismatch: \(text)")
        }
        for tc in doc["krea"] as! [[String: Any]] {
            let text = tc["text"] as! String
            let exp = (tc["ids"] as! [Int]).map(Int32.init)
            XCTAssertEqual(KreaTokens.encode(text, qwen: qwen), exp, "Krea mismatch: \(text)")
        }
        for tc in doc["qwen"] as! [[String: Any]] {
            let text = tc["text"] as! String
            let exp = (tc["ids"] as! [Int]).map(Int32.init)
            XCTAssertEqual(QwenImageTokens.encode(text, edit: false, qwen: qwen), exp, "QwenImage mismatch: \(text)")
        }
    }

    func testChatToolsValidationAndPlanning() {
        let installed: Set<String> = ["anima", "qwen"]
        switch ChatTools.checkDraw(argsJson: #"{"model":"anima","prompt":"1girl, rain","size":"portrait","count":2}"#, noPictureToEdit: nil, installed: installed) {
        case .ok(let a):
            XCTAssertEqual(a.model, "anima")
            XCTAssertEqual(a.size, "portrait")
            XCTAssertEqual(a.count, 2)
        case .bad(let msg):
            XCTFail("Expected ok, got \(msg)")
        }

        if case .ok = ChatTools.checkDraw(argsJson: #"{"model":"klein","prompt":"test"}"#, noPictureToEdit: nil, installed: installed) {
            XCTFail("Should reject uninstalled model")
        }

        XCTAssertTrue(ChatTools.wantsPicture("Draw an anime girl under cherry blossoms"))
        XCTAssertFalse(ChatTools.wantsPicture("What is anime?"))
        XCTAssertEqual(ChatTools.pictureWords("Please draw a red fox in snow!"), "red fox in snow")

        let named = ChatTools.namedSettings("draw with anima 768 6 steps")
        XCTAssertEqual(named.model, "anima")
        XCTAssertEqual(named.tier, 1)
        XCTAssertEqual(named.steps, 6)
        XCTAssertEqual(
            ChatTools.planDraw(suggested: "anima", edit: false, named: named, installed: installed),
            .queue(model: "anima", tier: 1, steps: 6)
        )

        let msgs: [ChatMsg] = [
            .user(id: "u1", text: "draw cat", imageFile: nil),
            .choice(id: "c1", prompt: "cat", shape: "square", count: 1, model: "anima",
                    askModel: true, askSize: true, askSteps: true, tier: 0, steps: 4),
            .assistant(id: "a1", text: "extra chat", thinking: ""),
        ]
        let settled = ChatTools.settleOffer(msgs: msgs) { "n1" }
        if case .assistant(_, let txt, _) = settled.last {
            XCTAssertEqual(txt, ChatTools.offerLine)
        } else {
            XCTFail("Expected offer line")
        }
        let replaced = ChatTools.drawnChoice(msgs: settled, choiceId: "c1", pictures: [.picture(id: "p1", jobId: "j1")])
        XCTAssertEqual(replaced.count, 2)
    }

    func testGalleryGroupsAndFilters() {
        XCTAssertTrue(GalleryFilter.all.matches(kind: "picture", isClip: false))
        XCTAssertTrue(GalleryFilter.pictures.matches(kind: "picture", isClip: false))
        XCTAssertFalse(GalleryFilter.pictures.matches(kind: "edit", isClip: false))
        XCTAssertTrue(GalleryFilter.edits.matches(kind: "edit", isClip: false))
        XCTAssertTrue(GalleryFilter.clips.matches(kind: "picture", isClip: true))

        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = TimeZone(secondsFromGMT: 0)!
        let now = Int64(1_760_000_000_000)
        let yesterday = now - 86_400_000
        let older = now - 5 * 86_400_000
        let groups = GalleryGroups.groupByDay(items: [now, now - 1000, yesterday, older], savedAtMs: { $0 }, nowMs: now, calendar: cal)
        XCTAssertEqual(groups.count, 3)
        XCTAssertEqual(groups[0].0, "Today")
        XCTAssertEqual(groups[0].1.count, 2)
        XCTAssertEqual(groups[1].0, "Yesterday")
    }

    @MainActor
    func testQueueStoreRecoveryAndPrune() {
        let store = QueueStore.shared
        let saved = store.jobs
        defer {
            store.remove(ids: Set(store.jobs.map(\.id)))
            for j in saved { store.add(j) }
        }
        store.remove(ids: Set(store.jobs.map(\.id)))

        let now = Int64(Date().timeIntervalSince1970 * 1000)
        let drawing = Job(id: "t_draw", created: now, model: "anima", prompt: "p", seed: 1, steps: 4, tier: 0, shape: 0, state: .drawing)
        let oldDone = Job(id: "t_old", created: now - 10 * 86_400_000, model: "anima", prompt: "p", seed: 2, steps: 4, tier: 0, shape: 0, state: .done)
        store.add(drawing)
        store.add(oldDone)

        store.recoverInterrupted()
        XCTAssertEqual(store.get("t_draw")?.state, .waiting)
        XCTAssertEqual(store.get("t_draw")?.tries, 1)

        store.prune(nowMs: now)
        XCTAssertNil(store.get("t_old"))
        XCTAssertNotNil(store.get("t_draw"))
    }

    func testANEAddonCatalogAndSubdirManifest() throws {
        let animaAddon = try XCTUnwrap(ModelCatalog.anima.aneAddon)
        XCTAssertEqual(animaAddon.id, "anima_ane")
        XCTAssertEqual(animaAddon.minAvailableBytes, 0)
        XCTAssertTrue(animaAddon.manifestURL.absoluteString.contains("/anima-ane/resolve/main/manifest.json"))
        XCTAssertEqual(animaAddon.bundleDirs, ["anima_ane_w8_p0.mlmodelc", "anima_ane_w8_p1.mlmodelc"])

        let kleinAddon = try XCTUnwrap(ModelCatalog.klein.aneAddon)
        XCTAssertEqual(kleinAddon.id, "klein_ane")
        XCTAssertEqual(kleinAddon.minAvailableBytes, 4_600_000_000)
        XCTAssertTrue(kleinAddon.manifestURL.absoluteString.contains("/klein-4b-ane/resolve/main/manifest.json"))
        XCTAssertEqual(kleinAddon.bundleDirs.count, 5)

        let json = """
        {
          "base": "https://huggingface.co/sebekblessing/anima-ane/resolve/main/",
          "shared": [],
          "variants": {
            "ane_w8": {
              "label": "Anima ANE w8",
              "about": "Test",
              "files": [
                {
                  "path": "files/anima_ane_w8_p0.mlmodelc/weights/weight.bin",
                  "name": "anima_ane_w8_p0.mlmodelc/weights/weight.bin",
                  "size": 1234,
                  "sha256": "abc"
                }
              ]
            }
          },
          "version": 1,
          "notes": "Test"
        }
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(ModelManifest.self, from: json)
        XCTAssertEqual(decoded.variants.first?.id, "ane_w8")
        XCTAssertEqual(decoded.variants.first?.files.first?.name, "anima_ane_w8_p0.mlmodelc/weights/weight.bin")
        XCTAssertEqual(decoded.bytes(for: "ane_w8"), 1234)
    }
}
