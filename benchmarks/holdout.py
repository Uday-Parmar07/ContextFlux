"""Independent post-freeze fixtures for offline retrieval and compression evaluation."""

from contextflux.compressors.rag_compressor import RAGDocument


def fixtures(case):
    """Distinct passages and labels from development. No tuning on these questions."""
    background = [
        "A lab assistant reorders microscope slides from the university bookstore.",
        "Fire crews inspect mountain trails before the climbing season begins.",
        "Guests should leave umbrellas at reception when visiting the gallery.",
        "The bakery moved its wholesale deliveries to the rear door.",
        "Technicians run a cable through the ceiling to power the projector.",
        "Every display includes a description in the local dialect.",
        "A film crew recorded the entire journey through the delta.",
        "Cooks prepare meals in a kitchen across the street from the theatre.",
        "Veterinarians offer advice on feeding older pets at home.",
        "The call centre records satisfaction surveys after resolving requests.",
        "Field crews examine crop growth during the rainy season.",
        "The weather bureau broadcasts marine forecasts by radio.",
        "Spare oxygen cylinders are kept inside a ventilated cabinet.",
        "The city contracts a local company to repair streetlights.",
        "A shared desk provides access to colour printers and scanners.",
        "Road maintenance staff redirect traffic away from the parade route.",
        "Receptionists distribute temporary passes to visitors at the front gate.",
        "The festival handbook contains directions to public restrooms.",
        "A caterer prepares breakfast for travellers on early departures.",
        "Wildlife officers record migration patterns near the northern border.",
        "Employees attend a workshop about respectful workplace communication.",
        "The hotel charges extra for laundry and room service.",
        "A band performs folk songs on the steps of the courthouse.",
        "Repair crews inspect bicycle racks after snow removal.",
        "Printed newsletters arrive at the clinic by regular mail.",
        "The port authority directs freight vessels to the industrial pier.",
        "Courier vehicles use the service road behind the warehouses.",
        "Bank tellers accept deposits at the main branch on weekdays.",
        "The head gardener presents a lecture on growing herbs indoors.",
        "Each station has a sign showing the direction of travel.",
        "Visitors take a walking tour around the district with a guide.",
        "Commuters purchase paper tickets at a kiosk beside the entrance.",
    ]
    result = []

    def add(name, query, evidence, required=(), distractors=None):
        texts = background.copy()
        for i, text in (distractors or {}).items():
            texts[i] = text
        for i, text in evidence.items():
            texts[i] = text
        docs = [
            RAGDocument(
                document_id=f"file-{i}",
                source={"manual": f"volume-{i}"},
                citation_id=f"cite-{i}",
                content=text,
            )
            for i, text in enumerate(texts)
        ]
        result.append(case(name, query, docs, set(evidence), {0, 31, *required}))

    add(
        "paraphrase",
        "How do I get money back for a cancelled flight?",
        {12: "Airline passengers may obtain reimbursement by submitting a refund form online."},
    )
    add(
        "identifier",
        "Explain TXN-807B",
        {21: "TXN-807B indicates a stale lease on the ledger."},
        (21, 6),
        {6: "TXN-807 indicates an expired service credential."},
    )
    add(
        "contradiction",
        "Are dogs allowed on passenger ferries?",
        {
            7: "Passenger ferries allow dogs on the outer deck.",
            24: "The operator says dogs are not allowed aboard passenger ferries.",
        },
        (24,),
    )
    add(
        "measurement",
        "What dose is specified for the standard calibration sample?",
        {16: "The standard calibration sample requires 2.75 ml."},
        (16, 3),
        {3: "A control sample uses 2.57 ml during calibration."},
    )
    duplicate = "The apprenticeship office accepts applications from recent graduates."
    add(
        "duplicate",
        "Who accepts graduate apprenticeship applications?",
        {9: duplicate, 18: duplicate},
    )
    add(
        "multi",
        "How do research teams reserve a telescope?",
        {
            11: "Research teams must request telescope time from the observatory director.",
            25: "Astronomers must also register their observation window on the shared calendar.",
        },
    )
    add(
        "noise",
        "Where should damaged batteries go?",
        {20: "Workers deposit damaged batteries in the hazardous waste locker."},
        (),
        {
            10: "Fresh batteries go in the equipment drawer.",
            14: "Damaged tools go to the supervisor for repair.",
        },
    )
    add(
        "exhaustive",
        "Compare every flood response recommendation",
        {
            5: "The flood response manual recommends evacuating the lower valley.",
            23: "The regional flood response guide recommends using the hilltop shelter.",
        },
        tuple(range(32)),
    )
    return result
