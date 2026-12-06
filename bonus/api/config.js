module.exports = (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  res.status(200).json({ url: process.env.RENDER_URL || "" });
};
