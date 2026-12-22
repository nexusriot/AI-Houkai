# Packeta cutover

We moved every Packeta shipment from the old file drop to their new REST interface over one weekend. This page records what was done, in order, so the next carrier move can copy it.

On Friday evening the nightly file drop was switched off. From that moment nothing left our side until the new adapter was enabled, so labels bought on Friday night waited in the outbox.

They were released on Saturday at seven, oldest first, two hundred a minute. Going faster made the other side answer with errors, and the first attempt had to be stopped after ten minutes.

## Pickup points

The list of pickup points is no longer sent with each label. It is downloaded once a day and kept in our own table, because the lookup on their side takes several seconds.

A point that disappears from the download is not deleted at once. It is hidden from the checkout and removed after thirty days, since parcels may still be on their way to it.

## Going back

The old path was kept for two weeks. Flipping the carrier flag sent new labels through the file drop again; labels already created on the new side stayed there and had to be finished by hand.

After those two weeks the credentials for the file drop were cancelled, so there is no longer a way back. Problems are now fixed forward in the adapter.
