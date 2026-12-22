"""Reviewed target nouns for the 240 real G1 instructions.

Match the complete command. A nearby paraphrase does not inherit its labels.
Multi-object or unclear routes have deliberately empty fields or no entry.
These are requested goals, never object detections or achieved outcomes.
"""

from typing import NamedTuple


class Focus(NamedTuple):
    verb: str = ""
    item: str = ""
    place: str = ""
    walk_to: str = ""
    wipe: str = ""


REVIEWED = {
    "Arrange potato chips on table.": Focus(verb="arrange", item="chips"),
    "Arrange the slippers neatly on the shoe rack.": Focus(
        verb="arrange", item="slippers", place="on the rack"
    ),
    "Arrange the table.": Focus(verb="arrange", item="table"),
    "Bend down, pick up the garbage bag and throw it into the large trash can.": Focus(
        verb="pick", item="trash bag", place="in the bin"
    ),
    "Close laptop and store in cabinet.": Focus(
        verb="move", item="laptop", place="in the cabinet"
    ),
    "Collect laundry into basket.": Focus(
        verb="gather", item="laundry", place="in the basket"
    ),
    "Collect the bowls on the table into the dishwasher.": Focus(
        verb="gather", item="bowls", place="in the dishwasher"
    ),
    "Collect the plates into the dishwasher": Focus(
        verb="gather", item="plates", place="in the dishwasher"
    ),
    "Collect toothpaste into basket.": Focus(
        verb="gather", item="toothpaste", place="in the basket"
    ),
    "Confirm that the wash cycle has finished and open the dishwasher door. Bend down and remove the tableware one item at a time. Place it on the drying rack to drain.": Focus(
        verb="pick", item="tableware", place="on the rack"
    ),
    "Fetch a towel to wipe the computer screen and water stains, then put the towel back into the storage basket.": Focus(
        verb="pick", item="towel", place="in the basket", wipe="screen"
    ),
    "Fetch towel wipe desk water return to basket.": Focus(
        verb="pick", item="towel", place="in the basket", wipe="desk"
    ),
    "Grasp the electric wire from the current position, lift it, and place it inside the box.": Focus(
        verb="pick", item="wire", place="in the box"
    ),
    "Hang the clothes on the sofa on the clothes rack.": Focus(
        verb="hang", item="clothes", place="on the rack"
    ),
    "Hang the clothes on the sofa onto the hanger.": Focus(
        verb="hang", item="clothes", place="on the hanger"
    ),
    "Lift the tableware clearing storage box walk to the dishwasher and place it on the adjacent table.": Focus(
        verb="pick", item="box", place="on the table", walk_to="dishwasher"
    ),
    "Locate the parts on the ground, pick them up one by one, and steadily place them on the shelf.": Focus(
        verb="pick", item="parts", place="on the shelf"
    ),
    "Make the bed": Focus(verb="arrange", item="bed"),
    "Make the bed neatly": Focus(verb="arrange", item="bed"),
    "Making the bed.": Focus(verb="arrange", item="bed"),
    "Microwave the bowl then serve to dining table.": Focus(
        verb="move", item="bowl", place="on the table"
    ),
    "Move box from one shelf to another.": Focus(
        verb="move", item="box", place="on the shelf"
    ),
    "Move parts from the plastic box to the shelf.": Focus(
        verb="move", item="parts", place="on the shelf"
    ),
    "Move the box to the shelf.": Focus(verb="move", item="box", place="on the shelf"),
    "Move the hazardous goods box to target shelf.": Focus(
        verb="move", item="box", place="on the shelf"
    ),
    "Move the parts to another shelf.": Focus(
        verb="move", item="parts", place="on the shelf"
    ),
    "Open the drawer and pick up the medicine": Focus(verb="pick", item="medicine"),
    "Organize the slippers on the shoe rack.": Focus(
        verb="arrange", item="slippers", place="on the rack"
    ),
    "Organize washtable.": Focus(verb="arrange", item="wash table"),
    "Pack water bottle into delivery box.": Focus(
        verb="move", item="bottle", place="in the box"
    ),
    "Parcel CrossRegion Sorting.": Focus(verb="sort", item="parcels"),
    "Pick cloth on bed and put in laundry.": Focus(
        verb="pick", item="cloth", place="in the laundry"
    ),
    "Pick out the bad vegetables.": Focus(verb="pick", item="bad vegetables"),
    "Pick produce and place in basket.": Focus(
        verb="pick", item="produce", place="in the basket"
    ),
    "Pick produce and place in cart.": Focus(
        verb="pick", item="produce", place="in the cart"
    ),
    "Pick up all the scattered cushions and arrange them neatly on the sofa.": Focus(
        verb="pick", item="cushions", place="on the sofa"
    ),
    "Pick up bed clothes into laundry basket.": Focus(
        verb="pick", item="bed clothes", place="in the basket"
    ),
    "Pick up bowl and put in another bowl.": Focus(
        verb="pick", item="bowl", place="in another bowl"
    ),
    "Pick up box from shelf and place it on the trolley.": Focus(
        verb="pick", item="box", place="on the trolley"
    ),
    "Pick up bread and put in bowl.": Focus(
        verb="pick", item="bread", place="in the bowl"
    ),
    "Pick up bread.": Focus(verb="pick", item="bread"),
    "Pick up cushions and gather them together orderly.": Focus(
        verb="gather", item="cushions"
    ),
    "Pick up cushions.": Focus(verb="pick", item="cushions"),
    "Pick up fried chicken leg.": Focus(verb="pick", item="chicken leg"),
    "Pick up plate and put it in disinfection and close the door.": Focus(
        verb="pick", item="plate"
    ),
    "Pick up plate with bread and put on another plate.": Focus(
        verb="pick", item="plate", place="on another plate"
    ),
    "Pick up rubbish on toilet floor and throw into trash can.": Focus(
        verb="pick", item="rubbish", place="in the bin"
    ),
    "Pick up steak and put in plate.": Focus(
        verb="pick", item="steak", place="on the plate"
    ),
    "Pick up the clothes and place them into the washing machine": Focus(
        verb="pick", item="clothes", place="in the washer"
    ),
    "Pick up the clothes from the bed and place them into the basket": Focus(
        verb="pick", item="clothes", place="in the basket"
    ),
    "Pick up the clothes placed on the toilet cover and water tank, and put them away properly.": Focus(
        verb="pick", item="clothes"
    ),
    "Pick up the clothes placed on the washing machine and put them away properly.": Focus(
        verb="pick", item="clothes"
    ),
    "Pick up the clothing scattered on the floor. Separate dirty clothes from clean clothes that can be folded. Place them in their respective laundry baskets.": Focus(
        verb="pick", item="clothes", place="in the baskets"
    ),
    "Pick up the express parcel, identify destination address, sort it to the corresponding regional chute for cross-region transit.": Focus(
        verb="sort", item="parcel", place="in the chute"
    ),
    "Pick up the parcel on the ground and place it on the conveyor belt.": Focus(
        verb="pick", item="parcel", place="on the belt"
    ),
    "Pick up the tissue on the wash basin and place it on the toilet tank.": Focus(
        verb="pick", item="tissue", place="on the tank"
    ),
    "Pick up the tissue on the wash basin and put it into its designated storage position.": Focus(
        verb="pick", item="tissue", place="in storage"
    ),
    "Pick vegetable in the basket": Focus(verb="pick", item="vegetable"),
    "Pick vegetable in the basket.": Focus(verb="pick", item="vegetable"),
    "Place the bowls underneath the cabinet for storage.": Focus(
        verb="move", item="bowls", place="under the cabinet"
    ),
    "Place the green apples into the box.": Focus(
        verb="move", item="apples", place="in the box"
    ),
    "Push cart to produce shelf.": Focus(verb="push", item="cart"),
    "Put apple in box.": Focus(verb="move", item="apple", place="in the box"),
    "Put bowl into disinfection cabinet and close door.": Focus(
        verb="move", item="bowl", place="in the cabinet"
    ),
    "Put clothes into basket.": Focus(
        verb="move", item="clothes", place="in the basket"
    ),
    "Put cup in trash can close cabinet door.": Focus(
        verb="move", item="cup", place="in the trash"
    ),
    "Put fruit in basket.": Focus(verb="move", item="fruit", place="in the basket"),
    "Put goods back to shelf.": Focus(verb="move", item="goods", place="on the shelf"),
    "Put produce and place in cart into the produce shelf.": Focus(
        verb="move", item="produce", place="on the shelf"
    ),
    "Put the box containing tableware back into the cabinet.": Focus(
        verb="move", item="box", place="in the cabinet"
    ),
    "Put the clothes into the washing machine.": Focus(
        verb="move", item="clothes", place="in the washer"
    ),
    "Put the fruit from the cabinet onto the plate.": Focus(
        verb="move", item="fruit", place="on the plate"
    ),
    "Put the goods from the bottom shelf into the shopping basket, then go to the checkout counter.": Focus(
        verb="move", item="goods", place="in the basket"
    ),
    "Put the goods on the table back onto the shelves and tidy them up.": Focus(
        verb="move", item="goods", place="on the shelves"
    ),
    "Put the items on the table back to the shelf.": Focus(
        verb="move", item="items", place="on the shelf"
    ),
    "Put the towel on the wash counter into the sink.": Focus(
        verb="move", item="towel", place="in the sink"
    ),
    "Put the yida gum on the shelf.": Focus(
        verb="move", item="gum", place="on the shelf"
    ),
    "Put water bottle on refrigerator door and close it.": Focus(
        verb="move", item="bottle", place="on the fridge door"
    ),
    "Reach into fridge take out drink.": Focus(verb="pick", item="drink"),
    "Replace scattered parts to target shelf.": Focus(
        verb="move", item="parts", place="on the shelf"
    ),
    "Replace toilet paper.": Focus(verb="move", item="toilet paper"),
    "Replace trash bag and carry to outdoor bin.": Focus(
        verb="move", item="trash bag", place="in the bin"
    ),
    "Restock drinks on shelf.": Focus(verb="move", item="drinks", place="on the shelf"),
    "Return unwanted items to shelf.": Focus(
        verb="move", item="items", place="on the shelf"
    ),
    "Smooth out and arrange the bed sheet to make it neat and tidy.": Focus(
        verb="arrange", item="sheet"
    ),
    "Sort the spoiled vegetable and throw the spoiled ones into the trash bin.": Focus(
        verb="sort", item="vegetables", place="in the trash"
    ),
    "Squat down and place takeout boxes into the designated storage area.": Focus(
        verb="move", item="boxes", place="in storage"
    ),
    "Squat down to pick up the fallen vegetables and put them in the sink.": Focus(
        verb="pick", item="vegetables", place="in the sink"
    ),
    "Squat down to pick up the fallen water bottle and put it in the trash can.": Focus(
        verb="pick", item="bottle", place="in the trash"
    ),
    "Take down towel put in basket.": Focus(
        verb="pick", item="towel", place="in the basket"
    ),
    "Take down towel to basket.": Focus(
        verb="pick", item="towel", place="in the basket"
    ),
    "Take items from shelf put on table.": Focus(
        verb="pick", item="items", place="on the table"
    ),
    "Take mineral water and place it on the table.": Focus(
        verb="pick", item="water", place="on the table"
    ),
    "Take package from conveyor put into tote.": Focus(
        verb="pick", item="package", place="in the tote"
    ),
    "Take the goods from the turnover box one by one, and place them stably on the designated position of the shelf.": Focus(
        verb="pick", item="goods", place="on the shelf"
    ),
    "Take the plate from the sink, put it into the dishwasher.": Focus(
        verb="pick", item="plate", place="in the dishwasher"
    ),
    "Take the vegetables from the basket, put them into the sink.": Focus(
        verb="pick", item="vegetables", place="in the sink"
    ),
    "Take the vegetables out of the refrigerator and place them in the sink.": Focus(
        verb="pick", item="vegetables", place="in the sink"
    ),
    "Take towel from towel rack put in washing machine.": Focus(
        verb="pick", item="towel", place="in the washer"
    ),
    "Tidy both corners of the quilt.": Focus(verb="arrange", item="quilt"),
    "Tidy the bed.": Focus(verb="arrange", item="bed"),
    "Tidy up the basket and put it back.": Focus(verb="arrange", item="basket"),
    "Tidy up the toys, put them into the cabinet and close the door.": Focus(
        verb="move", item="toys", place="in the cabinet"
    ),
    "Towel wipe table to basket.": Focus(
        verb="move", item="towel", place="in the basket", wipe="table"
    ),
    "Transfer hazardous goods parcels one by one, and place them stably to the designated area.": Focus(
        verb="move", item="parcels"
    ),
    "Unload items from tote to table.": Focus(
        verb="move", item="items", place="on the table"
    ),
    "Use a towel to wipe the surface of the toilet.": Focus(wipe="toilet"),
    "Walk over and take plastic housings, then place them on the shelf.": Focus(
        verb="pick", item="plastic housings", place="on the shelf"
    ),
    "Walk over and take three plastic housings, then place them on the shelf.": Focus(
        verb="pick", item="plastic housings", place="on the shelf"
    ),
    "Walk over to the cabinet, pick up the folder, carry it to the office cabinet, place the folder inside the office cabinet, then close the office cabinet door.": Focus(
        verb="pick", item="folder", place="in the cabinet"
    ),
    "Walk over to the sink, pick up the cup, carry it to the dishwasher, place the cup inside the dishwasher, then close the dishwasher door.": Focus(
        verb="pick", item="cup", place="in the dishwasher"
    ),
    "Walk sink pick cup put dishwasher close door.": Focus(
        verb="pick", item="cup", place="in the dishwasher"
    ),
    "Walk to cabinet throw bottle to trash close cabinet door.": Focus(
        verb="move", item="bottle", place="in the trash", walk_to="cabinet"
    ),
    "Walk to shelf, organize misplaced goods, keep shelf neat.": Focus(
        verb="arrange", item="goods", walk_to="shelf"
    ),
    "Walk to the cabinet, take the napkins inside the cabinet, turn around and walk to the tea table, place them on the tea table, go back to the cabinet and close it.": Focus(
        verb="pick", item="napkins", place="on the table"
    ),
    "Walk to the coffee table, pick up a book and support it with your hand, walk to the bookshelf, place the book on the bookshelf, pick up another book on the cabinet, and arrange the books neatly.": Focus(
        verb="pick", item="book", place="on the bookshelf"
    ),
    "Walk to the coffee table, pick up the pillow on the coffee table, place the pillow on the sofa and make sure it is neatly arranged, turn around and walk to the cabinet, then close the cabinet.": Focus(
        verb="pick", item="pillow", place="on the sofa"
    ),
    "Walk to the dining table. Gather the plates, cups, and packaging waste on the table. Put the plates, cups, and packaging waste into the trash bin.": Focus(
        walk_to="dining table"
    ),
    "Walk to the dishwasher, bend down, and open its door. Take the tableware out of the collection box and place each item in the dish rack. Set the empty box aside, close the dishwasher door and start the wash cycle.": Focus(
        walk_to="dishwasher"
    ),
    "Walk to the shelf. Raise your arms and place the goods on the upper shelf. Make sure their labels face outward.": Focus(
        verb="move", item="goods", place="on the shelf", walk_to="shelf"
    ),
    "Walk to the side of the bed foot. One pillow tilts at the middle of the bed. Grab the corner of one pillow with one hand, lift it and lay it flat on one third area of the bed surface. Keep its long side parallel to the headboard with deflection within 15 degrees. Press the surface of both pillows with palms to make them placed side by side with uniform spacing.": Focus(
        verb="pick", item="pillow", place="on the bed", walk_to="bed"
    ),
    "Walk to the sofa, pick up the coat with one hand, adjust your grip to keep the collar facing upward. Carry the coat to the floor clothes rack, hang the coat on the hanger and make sure it hangs securely.": Focus(
        verb="pick", item="coat", place="on the hanger"
    ),
    "Walk to the sofa, pick up the cushion on the sofa. Walk to the chair, place the cushion on the chair and straighten it.": Focus(
        verb="pick", item="cushion", place="on the chair"
    ),
    "Walk to the washing machine and open its door. Put the dirty clothes into the drum. Close the washing machine door.": Focus(
        verb="move", item="clothes", place="in the washer", walk_to="washer"
    ),
    "Walk to the workstation. Gather the documents scattered on the desk. Sort them into the document tray.": Focus(
        verb="gather", item="documents", place="in the tray", walk_to="workstation"
    ),
    "Walk up to the chair, pick up the pillow on the chair with both hands. Walk to one side of the sofa, place the pillow on the seat against the backrest and straighten it. Walk over to the other pillow on the floor, bend down or squat, pick it up with both hands, then put the pillow on the other side of the sofa and adjust its position, so that the two pillows lean against each side of the sofa respectively.": Focus(
        verb="pick", item="pillow", place="on the sofa"
    ),
    "Walk up to the small cabinet, open the drawer, take out the box inside the drawer, close the drawer, turn around and walk to the tea table, place the box on the tea table.": Focus(
        verb="pick", item="box", place="on the table"
    ),
    "Walk up to the tea table, throw the trash on the tea table into the bin, take the cleaning cloth out of the tray, wipe the tea table, and put the cloth back.": Focus(
        walk_to="tea table", wipe="tea table"
    ),
    "Washer clothes to washer.": Focus(
        verb="move", item="clothes", place="in the washer"
    ),
    "Wipe away the water stains from the table.": Focus(wipe="table"),
    "Wipe mirror with pink towel.": Focus(wipe="mirror"),
    "Wipe sink with pink towel.": Focus(wipe="sink"),
    "Wipe the table with a cloth and put it in the basket.": Focus(
        verb="move", item="cloth", place="in the basket", wipe="table"
    ),
    "Wipe toilet and drop towel into basket.": Focus(
        verb="move", item="towel", place="in the basket", wipe="toilet"
    ),
    "get the vegetables into the basket": Focus(
        verb="move", item="vegetables", place="in the basket"
    ),
    "pick up clothes into the bucket": Focus(
        verb="pick", item="clothes", place="in the bucket"
    ),
    "pick up fruits into the plate": Focus(
        verb="pick", item="fruit", place="on the plate"
    ),
    "pick up plates and place into dishwasher.": Focus(
        verb="pick", item="plates", place="in the dishwasher"
    ),
    "pick up the cushion and take it to the sofa": Focus(
        verb="pick", item="cushion", place="on the sofa"
    ),
    "pick up the drink and place into the basket.": Focus(
        verb="pick", item="drink", place="in the basket"
    ),
    "pick up the fruit to the plate": Focus(
        verb="pick", item="fruit", place="on the plate"
    ),
    "pick up the fruits from the basket on one side to the basket on the other side": Focus(
        verb="pick", item="fruit", place="in the basket"
    ),
    "pick up the snacks into the basket": Focus(
        verb="pick", item="snacks", place="in the basket"
    ),
    "push the wheelchair next to the bed": Focus(verb="push", item="wheelchair"),
    "put the empty folder in the office cabinet": Focus(
        verb="move", item="folder", place="in the cabinet"
    ),
    "put vegetables into the basket": Focus(
        verb="move", item="vegetables", place="in the basket"
    ),
    "take the drinks into the refrigerator": Focus(
        verb="move", item="drinks", place="in the fridge"
    ),
}


def target_clause(focus, base, arm, hand):
    """Express a requested purpose, never successful contact or object state."""
    if hand in (7, 8):
        return None
    side = (
        ("my left arm", "my right arm", "both arms")[(arm - 1) // 7]
        if 1 <= arm <= 21
        else ""
    )
    fingers = (
        ("my left hand", "my right hand", "both hands")[(hand - 1) // 2]
        if 1 <= hand <= 6
        else ""
    )
    item, verb = focus.item, focus.verb
    movable = verb in ("pick", "move", "gather", "sort", "hang")
    if hand in (1, 3, 5) and movable and focus.place:
        action = f"open {fingers}"
        goal = f"put the {item} {focus.place}"
    elif hand in (2, 4, 6) and movable:
        action = f"close {fingers}"
        goal = f"grasp the {item}"
    elif focus.wipe and arm in (3, 4, 10, 11, 17, 18):
        action = f"move {side} sideways"
        goal = f"wipe the {focus.wipe}"
    elif arm in (1, 8, 15) and item:
        action = f"reach with {side}"
        purpose = {"pick": "pick up", "hang": "hang up"}.get(verb, verb)
        goal = f"{purpose} the {item}"
    elif arm in (5, 12, 19) and movable:
        action = f"raise {side}"
        goal = f"lift the {item}"
    elif arm == 22 and verb == "gather":
        action = "bring my wrists together"
        goal = f"gather the {item}"
    elif base in (5, 9) and focus.walk_to:
        action = "move forward"
        goal = f"approach the {focus.walk_to}"
    else:
        return None
    return f"I {action} to {goal}.", goal, "task_intent"
