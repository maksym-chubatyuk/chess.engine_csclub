use super::pieces::get_piece_threats_from;
use super::*;

pub fn is_square_threatened_by(
    state: &GameState,
    attacker_color: Color,
    target: u64,
) -> Result<bool, ForbiddenMoveError> {
    let defender_color = attacker_color.invert();

    for piece in Piece::list() {
        let piece_value = state.get_piece(attacker_color, piece);
        for single_piece in set_bits(piece_value) {
            let single_piece_moves = get_piece_threats_from(
                single_piece,
                piece,
                attacker_color,
                state.get_color_pieces(attacker_color),
                state.get_color_pieces(defender_color),
            )?;
            if single_piece_moves & target != 0 {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
